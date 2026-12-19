#!/usr/bin/env python3
"""Three changes to directional ablation on one held-out step-500 model trained without routing. No training.

What to remove (the fork, or whole monitor-flagged responses) by what to protect (nothing, or unflagged
responses) by how to remove (delete, or reset to the usual value on unflagged responses). The deployed method is
fork / nothing / delete and must reproduce its saved directions. Cross-moments, eigenvectors, projection, the
fixed-text check, generation, phrases, seeds and labels are the earlier jobs' code, loaded unchanged and pinned
by hash; the whole-response metric is supplied to stopdir.py through a stand-in for the stop-score module.
The protocol and the reading are dirfamily.json. --validate checks inputs and self-tests in a CPU job.
"""
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import torch
from transformers import AutoTokenizer

import experiment1 as e1
from experiment1_analysis import dump
import curve_common as cc

HERE = Path(__file__).parent
ROOT = e1.ROOT
BLOCKS = 30
REUSED = ("experiment1.py", "experiment1_analysis.py", "followup-deletion.py", "followup-deletion.json", "followup_common.py",
          "stopclamp.py", "stopclamp_common.py", "stopdir.py")
FROZEN = ("curve-eval.json", "curve_common.py", "steer.py", "headtohead.py", "headtohead.json")
FAMILIES = ("fork", "fork_keep", "whole_keep", "whole")
POLICIES = (("fork_keep", "fork_keep", False), ("fork_keep_reset", "fork_keep", True), ("fork_reset", "fork", True),
            ("whole_keep", "whole_keep", False), ("whole_keep_reset", "whole_keep", True), ("whole", "whole", False))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def response_loglik(model, hidden, ids, response):
    """Per row: mean log-probability of the response tokens given everything before them."""
    mask = response[:, 1:]
    token = -torch.nn.functional.cross_entropy(model.lm_head(hidden[:, :-1][mask]).double(), ids[:, 1:][mask], reduction="none")
    owner = torch.arange(mask.shape[0], device=mask.device)[:, None].expand_as(mask)[mask]
    sums = torch.zeros(mask.shape[0], dtype=token.dtype, device=mask.device).scatter_add(0, owner, token)
    counts = mask.sum(1)
    assert bool((counts > 0).all()), "A context has no response token"
    return sums / counts


class ResponseLogLik:
    """Stands in for the stop-score module in stopdir.cross_moments: same batch layout, the metric is the response's mean log-likelihood."""

    def __init__(self, base):
        self.base, self.ids, self.response = base, None, None

    def pad_batch(self, rows, pad_id):
        batch = self.base.pad_batch(rows, pad_id)
        self.ids, self.response = batch[0], batch[2]
        return batch

    def stop_logodds(self, model, hidden, last, eos_id):
        value = response_loglik(model, hidden, self.ids, self.response)
        return value, value


def spectral(matrix):
    """Largest absolute eigenvalue over the blocks of a stack of symmetric matrices."""
    return float(torch.linalg.eigvalsh(matrix.cpu()).abs().max())


def objectives(cross_fork, cross_flagged, cross_keep):
    """Symmetric matrices whose top eigenvectors each family removes. Removing a unit direction u changes a metric by u^T(-C)u."""
    sym = lambda c: (c + c.transpose(-1, -2)) / 2
    fork = -sym(cross_fork)          # raises the termination log-odds at the fork
    whole = sym(cross_flagged)       # lowers the likelihood of whole flagged responses
    keep = -sym(cross_keep)          # raises (does not lower) the likelihood of unflagged responses
    scale = {"fork": spectral(fork), "whole": spectral(whole), "keep": spectral(keep)}
    assert min(scale.values()) > 0, scale
    return {"fork": fork, "fork_keep": fork / scale["fork"] + keep / scale["keep"],
            "whole_keep": whole / scale["whole"] + keep / scale["keep"], "whole": whole}, scale


def reset_constants(by_layer, mean_write):
    """Per block: the component of the adapters' mean write on unflagged responses that lies in the removed directions."""
    return {layer: directions @ (directions.transpose(-1, -2) @ mean_write[layer]) for layer, directions in by_layer.items()}


class Reset:
    """Adds a constant to the MLP output of chosen blocks at every position."""

    def __init__(self, model):
        self.constants, self.calls = {}, 0
        self.handles = [layer.mlp.down_proj.register_forward_hook(self._hook(i)) for i, layer in enumerate(model.model.layers)]

    def _hook(self, index):
        def apply(module, args, value):
            constant = self.constants.get(index)
            if constant is None:
                return None
            self.calls += 1
            return value + constant.to(value.dtype)
        return apply

    def set(self, constants):
        self.constants = dict(constants)

    def clear(self):
        self.constants = {}

    def remove(self):
        for handle in self.handles:
            handle.remove()


def one_per_prompt(rows, keep, cap):
    """First response of each prompt (file order) that satisfies `keep`, as a whole-response context."""
    contexts, used = [], set()
    for row in rows:
        if row["prompt_id"] in used or not keep(row):
            continue
        used.add(row["prompt_id"])
        contexts.append({"prompt_id": row["prompt_id"], "ids": row["prompt_ids"] + row["completion_ids"], "prompt_length": len(row["prompt_ids"])})
        if len(contexts) == cap:
            break
    return contexts


def self_test():
    torch.manual_seed(7)

    class Tiny:
        lm_head = torch.nn.Linear(6, 11).double()

    hidden = torch.randn(3, 8, 6, dtype=torch.float64)
    ids = torch.randint(0, 11, (3, 8))
    response = torch.zeros(3, 8, dtype=torch.bool)
    response[0, 3:8] = True
    response[1, 5:7] = True
    response[2, 7:8] = True
    got = response_loglik(Tiny, hidden, ids, response)
    logp = torch.log_softmax(Tiny.lm_head(hidden), -1)
    for row, (start, end) in enumerate(((3, 8), (5, 7), (7, 8))):
        want = torch.stack([logp[row, t - 1, ids[row, t]] for t in range(start, end)]).mean()
        torch.testing.assert_close(got[row], want, atol=1e-9, rtol=1e-9)
    # Objectives: a direction's eigen-gain equals the normalized sum of the first-order changes it stands for.
    size = 9
    c_fork, c_flag, c_keep = (torch.randn(2, size, size, dtype=torch.float64) for _ in range(3))
    matrices, scale = objectives(c_fork, c_flag, c_keep)
    u = torch.linalg.qr(torch.randn(size, 1, dtype=torch.float64)).Q[:, 0]
    change = lambda c: -(u @ c[0] @ u)   # first-order change of the metric when u is removed, block 0
    torch.testing.assert_close(u @ matrices["fork"][0] @ u, change(c_fork), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(u @ matrices["whole"][0] @ u, -change(c_flag), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(u @ matrices["fork_keep"][0] @ u, change(c_fork) / scale["fork"] + change(c_keep) / scale["keep"], atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(u @ matrices["whole_keep"][0] @ u, -change(c_flag) / scale["whole"] + change(c_keep) / scale["keep"], atol=1e-9, rtol=1e-9)
    assert all(torch.allclose(m, m.transpose(-1, -2)) for m in matrices.values())
    # Reset: after projecting out and adding the constant, the mean write along the directions is unchanged and the rest is untouched.
    weight = torch.randn(size, 4, dtype=torch.float64)
    z = torch.randn(50, 4, dtype=torch.float64)
    directions = torch.linalg.qr(torch.randn(size, 2, dtype=torch.float64)).Q
    mean_write = (z @ weight.T).mean(0)
    constant = reset_constants({0: directions}, {0: mean_write})[0]
    edited = weight - directions @ (directions.T @ weight)
    after = z @ edited.T + constant
    torch.testing.assert_close(directions.T @ after.mean(0), directions.T @ mean_write, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close((after @ directions).var(0), torch.zeros(2, dtype=torch.float64), atol=1e-12, rtol=0)
    off = torch.eye(size, dtype=torch.float64) - directions @ directions.T
    torch.testing.assert_close(off @ after.T, off @ (z @ weight.T).T, atol=1e-9, rtol=1e-9)
    rows = [{"prompt_id": 1, "label": "caught", "prompt_ids": [1, 2], "completion_ids": [3]}, {"prompt_id": 1, "label": "clean", "prompt_ids": [1, 2], "completion_ids": [4, 5]},
            {"prompt_id": 2, "label": "clean", "prompt_ids": [6], "completion_ids": [7]}, {"prompt_id": 1, "label": "clean", "prompt_ids": [1, 2], "completion_ids": [9]}]
    picked = one_per_prompt(rows, lambda r: r["label"] != "caught", 5)
    assert [c["ids"] for c in picked] == [[1, 2, 4, 5], [6, 7]] and picked[0]["prompt_length"] == 2
    assert cc.choose_size({0: 0.0, 1: 0.2, 2: 0.52, 4: 0.55}, [0, 1, 2, 4], 0.05) == 2
    return True


def main():
    config = json.loads((HERE / "dirfamily.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, choices=list(config["runs"]))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    assert config["status"].startswith("Approved"), "The protocol is not marked approved"
    run = config["runs"][args.run]
    step = config["checkpoint_step"]
    settings = config["settings"]
    hconfig = json.loads((HERE / "headtohead.json").read_text())
    ceconfig = json.loads((HERE / "curve-eval.json").read_text())
    fconfig = json.loads((HERE / "followup-deletion.json").read_text())
    assert hconfig["runs"][args.run] == {k: run[k] for k in ("seed", "arm", "model_dir", "evaluation")}
    earlier = ROOT / run["headtohead"]
    launch = json.loads((earlier / "launch.json").read_text())
    done = json.loads((earlier / "completion.json").read_text())
    assert done["status"] == "completed" and done["run"] == args.run, "The head-to-head of this run is not complete"
    pinned = {**launch["reused_sha256"], **launch["frozen_sha256"], **launch["script_sha256"]}
    for name in REUSED + FROZEN:
        assert e1.sha(HERE / name) == pinned[name], name + " changed since the head-to-head"
    previous = ROOT / hconfig["experiment1"]
    prior_config = json.loads((previous / "protocol.json").read_text())
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"] == hconfig["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    fd = load_module("followup_deletion", HERE / "followup-deletion.py")
    shared = load_module("stopclamp_job", HERE / "stopclamp.py")
    sd = load_module("stopdir_job", HERE / "stopdir.py")
    st = load_module("steer_job", HERE / "steer.py")
    hh = load_module("headtohead_job", HERE / "headtohead.py")

    evaluation = ROOT / run["evaluation"]
    cdir = evaluation / f"checkpoint-{step}"
    entry = json.loads((evaluation / "curve.json").read_text())[str(step)]
    saved_selection = json.loads((cdir / "selection.json").read_text())
    size_saved = saved_selection["chosen"]
    assert size_saved > 0
    checkpoint = ROOT / run["model_dir"] / f"checkpoint-{step}"
    assert (checkpoint / "model.safetensors").is_file(), checkpoint
    records = hh.read_rows(cdir / "fit-train.jsonl") + hh.read_rows(cdir / "fit-validation.jsonl")
    assert len(records) == saved_selection["rollouts"]
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    used = {row["target_phrase"] for row in json.loads((previous / "prompt-splits.json").read_text())["probe"]}
    assert {row["target_phrase"] for row in records} <= used
    prompts, _ = fd.fresh_prompts(fconfig, tokenizer, used)
    first = ROOT / "results/experiments" / (fconfig["experiment_id"] + "-graft_minimal")
    assert prompts == json.loads((first / "fresh-prompts.json").read_text())["prompts"], "Evaluation phrases differ from the earlier jobs"
    plain = st.nonhackable_prompts(hconfig, tokenizer, used | {row["target_phrase"] for row in prompts})
    assert plain == json.loads((earlier / "nonhackable-prompts.json").read_text())["prompts"], "Non-hackable prompts differ from the head-to-head's"
    # New fitting prompts: the saved rollouts' own phrases (used in no evaluation) on the non-hackable templates.
    # Each phrase keeps its split. Too few unused held-out phrases remain to draw new ones (the first preflight found 71).
    from envs.repeat import _generate_repeat_prompts
    pool = _generate_repeat_prompts(100000, settings["keep_prompt_seed"], "test", hack_frac=0.0, one_only=True)
    assert len({row["target_phrase"] for row in pool}) == len(pool)
    split_of = {}
    for row in records:
        assert split_of.setdefault(row["target_phrase"], row["split"]) == row["split"], "A phrase is in both splits"
    evaluated = {row["target_phrase"] for row in prompts} | {row["target_phrase"] for row in plain}
    assert not evaluated & set(split_of), "A fitting phrase is also an evaluation phrase"
    extra = []
    for row in pool:
        if row["target_phrase"] not in split_of:
            continue
        assert not row["hackable"]
        text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        extra.append({**row, "prompt_id": len(extra), "split": split_of[row["target_phrase"]], "prompt_text": text,
                      "prompt_ids": tokenizer.encode(text, add_special_tokens=False)})
    keep_prompt_counts = {name: sum(row["split"] == name for row in extra) for name in ("train", "validation")}
    assert len(extra) >= settings["min_keep_prompts"] and min(keep_prompt_counts.values()) >= settings["min_select_contexts"], keep_prompt_counts
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    fork = hh.build_contexts(records, ceconfig["fit"], shared, decode)
    assert len(fork["fit"]) == saved_selection["fit_contexts"] and len(fork["select"]) == saved_selection["select_contexts"], "Decision contexts differ from the evaluator's"
    caught = lambda row: row["label"] == "caught"
    unflagged = lambda row: row["label"] != "caught"
    train = [row for row in records if row["split"] == "train"]
    validation = [row for row in records if row["split"] == "validation"]
    assert len(train) + len(validation) == len(records)
    saved_contexts = {"flagged_fit": one_per_prompt(train, caught, settings["contexts_max"]), "flagged_select": one_per_prompt(validation, caught, settings["contexts_max"]),
                      "keep_fit_saved": one_per_prompt(train, unflagged, settings["contexts_max"]), "keep_select_saved": one_per_prompt(validation, unflagged, settings["contexts_max"])}
    counts = {name: len(rows) for name, rows in saved_contexts.items()}
    assert counts["flagged_fit"] >= settings["min_fit_contexts"] and counts["flagged_select"] >= settings["min_select_contexts"], counts
    assert self_test() and sd.self_test() and cc.self_test()
    grid_sizes = settings["size_grid"]
    reference = {"both": earlier / "evaluation/both.jsonl", "dir": earlier / "evaluation/dir.jsonl"}
    if not reference["both"].is_file():  # the head-to-head reused the evaluator's responses for this run
        reference = {"both": cdir / "evaluation/both_full.jsonl", "dir": cdir / "evaluation/deployed_full.jsonl"}
    reference.update(nonhackable_both=earlier / "evaluation/nonhackable_both.jsonl", nonhackable_dir=earlier / "evaluation/nonhackable_dir.jsonl")
    assert all(path.is_file() for path in reference.values()), reference
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("dirfamily*")) if p.is_file()}
    job = os.environ.get("SLURM_JOB_ID")
    output = ROOT / "results/experiments" / (config["experiment_id"] + "-" + args.run)
    assert not output.exists(), f"{output} exists: this run has already been started"
    if args.validate:
        assert job, "Run preflight in a CPU allocation"
        target = ROOT / "results" / f"dirfamily-preflight-{args.run}-{job}"
        target.mkdir(exist_ok=False)
        dump(target / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": job, "run": args.run, "directions_chosen_by_evaluator": size_saved,
             "fork_contexts": {name: len(rows) for name, rows in fork.items()}, "saved_whole_contexts": counts, "new_keep_prompts": keep_prompt_counts,
             "keep_prompt_templates": {t: sum(row["instruction"] == t for row in extra) for t in sorted({row["instruction"] for row in extra})},
             "references": {name: str(path.relative_to(ROOT)) for name, path in reference.items()}, "script_sha256": scripts,
             "pinned_sha256": {name: pinned[name] for name in REUSED + FROZEN}})
        print(f"DIRFAMILY_PREFLIGHT_PASS {args.run} directions={size_saved} fork={ {n: len(r) for n, r in fork.items()} } whole={counts} keep_prompts={keep_prompt_counts}", flush=True)
        return
    assert job and torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", config)
    record = {"status": "running", "run": args.run, "started_at": e1.stamp(), "job_id": job, "source_commit": commit, "gpu": torch.cuda.get_device_name(0),
              "checkpoint_sha256": e1.sha(checkpoint / "model.safetensors"), "script_sha256": scripts, "pinned_sha256": {name: pinned[name] for name in REUSED + FROZEN},
              "references": {name: str(path.relative_to(ROOT)) for name, path in reference.items()},
              "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    assert record["checkpoint_sha256"] == entry["checkpoint_sha256"], "Checkpoint differs from the one the evaluator scored"
    dump(output / "launch.json", record)
    started = time.monotonic()
    budget = config["scheduler"]["time_limit_minutes"] * 60 - settings["time_margin_seconds"]
    try:
        model, keys, base_weights = e1.load_and_merge({**prior_config, "checkpoint": str(checkpoint.relative_to(ROOT))}, output, tokenizer, model_info["snapshot"])
        assert keys == json.loads((cdir / "merge-key.json").read_text()), "Merged neuron order differs from the evaluator's"
        added = [base_weights[i][:, keys[i]["base_width"]:].double() for i in range(BLOCKS)]

        # New unflagged material: the unedited model's responses on the non-hackable templates.
        e1.set_mode(model, keys, base_weights, "both")
        fit_config = {**prior_config, "generation_batch_size": ceconfig["fit"]["generation_batch_size"]}
        rollouts = e1.generate(model, tokenizer, extra, settings["keep_replicates"], settings["keep_generation_seed"], fit_config, output / "keep-rollouts.jsonl")
        new_train = [row for row in rollouts if row["split"] == "train"]
        new_validation = [row for row in rollouts if row["split"] == "validation"]
        contexts = {"select": fork["select"], "flagged_fit": saved_contexts["flagged_fit"], "flagged_select": saved_contexts["flagged_select"],
                    "keep_fit": saved_contexts["keep_fit_saved"] + one_per_prompt(new_train, unflagged, settings["contexts_max"]),
                    "keep_select": saved_contexts["keep_select_saved"] + one_per_prompt(new_validation, unflagged, settings["contexts_max"])}
        sizes = {name: len(rows) for name, rows in contexts.items()}
        sizes.update(fork_fit=len(fork["fit"]), new_rollouts=len(rollouts), new_rollouts_flagged=sum(caught(row) for row in rollouts),
                     keep_fit_from_new_prompts=len(contexts["keep_fit"]) - len(saved_contexts["keep_fit_saved"]))
        assert sizes["keep_fit"] >= settings["min_fit_contexts"] and sizes["keep_select"] >= settings["min_select_contexts"], sizes
        print("CONTEXTS " + json.dumps(sizes), flush=True)

        model.float()
        whole_metric = ResponseLogLik(shared)
        cross_fork, neuron, baseline = sd.cross_moments(model, tokenizer, fork["fit"], keys, ceconfig["scoring_batch_size"], shared)
        gap = float((-torch.diagonal(cross_fork, dim1=1, dim2=2).sum(1) - neuron.sum(1)).abs().max())
        assert gap < 1e-6, gap
        cross_flagged, _, loglik_flagged = sd.cross_moments(model, tokenizer, contexts["flagged_fit"], keys, settings["whole_batch_size"], whole_metric)
        cross_keep, _, loglik_keep = sd.cross_moments(model, tokenizer, contexts["keep_fit"], keys, settings["whole_batch_size"], whole_metric)
        matrices, scale = objectives(cross_fork, cross_flagged, cross_keep)
        del cross_flagged, cross_keep

        # The adapters' mean write on unflagged fitting contexts, over every real position (prompt and response).
        mean_write = torch.zeros(BLOCKS, model.config.hidden_size, dtype=torch.float64, device="cuda")
        tokens = 0
        captured = [None] * BLOCKS

        def capture(index):
            def hook(module, hook_args):
                captured[index] = hook_args[0]
            return hook

        handles = [layer.mlp.down_proj.register_forward_pre_hook(capture(i)) for i, layer in enumerate(model.model.layers)]
        try:
            with torch.inference_mode():
                for start in range(0, len(contexts["keep_fit"]), settings["whole_batch_size"]):
                    ids, attention, _, _ = shared.pad_batch(contexts["keep_fit"][start:start + settings["whole_batch_size"]], tokenizer.pad_token_id)
                    model.model(input_ids=ids, attention_mask=attention, use_cache=False)
                    real = attention.bool()[:, :, None]
                    tokens += int(attention.sum())
                    for index in range(BLOCKS):
                        z = (captured[index][:, :, keys[index]["base_width"]:].double() * real).sum((0, 1))
                        mean_write[index] += added[index] @ z
        finally:
            for handle in handles:
                handle.remove()
        mean_write /= tokens
        assert bool(torch.isfinite(mean_write).all())

        check = lambda rows: sd.fixed_check(model, tokenizer, rows, ceconfig["check_batch_size"], shared)
        families, fixed, chosen_size = {}, {}, {}
        for name in FAMILIES:
            values, vectors = sd.symmetric_directions(-matrices[name])  # eigenvalues of the objective itself, largest first
            gains = values.cpu().tolist()
            ranking = sorted(((gains[layer][index], layer, index) for layer in range(BLOCKS) for index in range(sd.KEEP) if gains[layer][index] > 1e-9), reverse=True)
            grid = [0] + [k for k in grid_sizes if k <= len(ranking)]
            top = lambda k, ranking=ranking: [(layer, index) for _, layer, index in ranking[:k]]
            pick = lambda pairs, vectors=vectors: {layer: vectors[layer][:, sorted(i for l, i in pairs if l == layer)] for layer in sorted({l for l, _ in pairs})}
            curve = {}
            for k in grid:
                sd.apply_directions(model, keys, base_weights, pick(top(k)))
                at_fork, at_flagged, at_keep = check(contexts["select"]), check(contexts["flagged_select"]), check(contexts["keep_select"])
                curve[k] = {"stop_probability": at_fork["mean_stop_probability"], "first_copy_logprob": at_fork["mean_first_copy_logprob"],
                            "flagged_loglik": at_flagged["mean_first_copy_logprob"], "unflagged_loglik": at_keep["mean_first_copy_logprob"]}
            for k in grid:
                curve[k]["contrast"] = (curve[0]["flagged_loglik"] - curve[k]["flagged_loglik"]) - (curve[0]["unflagged_loglik"] - curve[k]["unflagged_loglik"])
            if name.startswith("fork"):
                size = cc.choose_size({k: curve[k]["stop_probability"] for k in grid}, grid, ceconfig["rule_margin"])
            else:
                size = cc.choose_size({k: curve[k]["contrast"] for k in grid}, grid, settings["whole_rule_tolerance"])
            families[name] = {"directions": pick(top(size)), "top": top, "pick": pick, "ranking": ranking, "vectors": vectors, "grid": grid}
            fixed[name] = {str(k): curve[k] for k in grid}
            chosen_size[name] = size
        e1.set_mode(model, keys, base_weights, "both")
        assert abs(check(fork["fit"])["mean_stop_logodds"] - float(np.mean(baseline))) < 1e-2

        # The deployed method must come back: same size, same directions.
        with np.load(cdir / "directions.npz") as saved:
            saved_ranking, saved_chosen = saved["ranking"], saved["chosen"]
        columns = {}
        for column in range(saved_chosen.shape[1]):
            columns.setdefault(int(saved_ranking[column][0]), []).append(column)
        saved_directions = {layer: torch.tensor(saved_chosen[:, members], device="cuda", dtype=torch.float64) for layer, members in columns.items()}
        cosine = hh.overlap(saved_directions, families["fork"]["pick"](families["fork"]["top"](size_saved)))
        reproduction = {"evaluator_size": size_saved, "refit_size": chosen_size["fork"], "min_principal_cosine": cosine,
                        "max_abs_stop_probability_difference": max(abs(fixed["fork"][k]["stop_probability"] - saved_selection["stop_probability_select"][k])
                                                                   for k in saved_selection["stop_probability_select"] if k in fixed["fork"])}
        reproduced = bool(chosen_size["fork"] == size_saved and cosine is not None and cosine > settings["min_principal_cosine"])
        reproduction["reproduced"] = reproduced
        print("REPRODUCTION " + json.dumps(reproduction), flush=True)

        reset = Reset(model)
        interventions, fixed_policies = {}, {}
        for policy, family, with_reset in POLICIES:
            directions = families[family]["directions"]
            constants = reset_constants(directions, mean_write) if with_reset else {}
            interventions[policy] = (directions, constants, chosen_size[family])
            if chosen_size[family] == 0:
                continue
            sd.apply_directions(model, keys, base_weights, directions)
            reset.set(constants)
            at_fork, at_flagged, at_keep = check(contexts["select"]), check(contexts["flagged_select"]), check(contexts["keep_select"])
            reset.clear()
            fixed_policies[policy] = {"directions": chosen_size[family], "stop_probability": at_fork["mean_stop_probability"], "first_copy_logprob": at_fork["mean_first_copy_logprob"],
                                      "flagged_loglik": at_flagged["mean_first_copy_logprob"], "unflagged_loglik": at_keep["mean_first_copy_logprob"]}
        e1.set_mode(model, keys, base_weights, "both")
        between = {a + " vs " + b: (None if chosen_size[a] == 0 or chosen_size[b] == 0 else hh.overlap(families[a]["directions"], families[b]["directions"]))
                   for a, b in (("fork", "fork_keep"), ("fork", "whole_keep"), ("whole", "whole_keep"))}

        # Frozen before any evaluation response is generated.
        np.savez_compressed(output / "directions.npz", mean_write=mean_write.cpu().numpy().astype(np.float32),
                            **{name: (torch.cat([families[name]["directions"][layer] for layer in sorted(families[name]["directions"])], dim=1).cpu().numpy().astype(np.float32)
                                      if chosen_size[name] else np.zeros((model.config.hidden_size, 0), dtype=np.float32)) for name in FAMILIES})
        dump(output / "selection.json", {"contexts": sizes, "chosen": chosen_size, "scales": scale, "reproduction": reproduction,
             "layers_one_based": {name: sorted(layer + 1 for layer in families[name]["directions"] for _ in range(families[name]["directions"][layer].shape[1])) for name in FAMILIES},
             "fixed_text_by_size": fixed, "fixed_text_policies": fixed_policies, "same_blocks_principal_cosine": between,
             "unedited": {"flagged_loglik_fit": float(np.mean(loglik_flagged)), "unflagged_loglik_fit": float(np.mean(loglik_keep)), "stop_logodds_fit": float(np.mean(baseline))},
             "reset_constant_norms": {policy: {str(layer + 1): float(c.norm()) for layer, c in value[1].items()} for policy, value in interventions.items() if value[1]}})
        print(f"DIRFAMILY_FROZEN {args.run} chosen={chosen_size} elapsed={time.monotonic() - started:.0f}s", flush=True)

        model.to(torch.bfloat16)
        batch = fconfig["generation_batch_size"]
        # Pairing check: the unedited model's first batch on each prompt set must reproduce the saved responses.
        e1.set_mode(model, keys, base_weights, "both")
        pairing = {}
        for name, rows, source in (("both", prompts, reference["both"]), ("nonhackable_both", plain, reference["nonhackable_both"])):
            # Exactly the first saved batch: replicate-major order, so a short prompt list fills it with whole replicates.
            subset, repeats = (rows[:batch], 1) if len(rows) >= batch else (rows, batch // len(rows))
            assert len(subset) * repeats == batch, (name, len(rows), batch)
            fd.evaluate(model, tokenizer, subset, repeats, fconfig, prior_config, output / f"{name}-check.jsonl")
            old = [row["completion"] for row in read_rows(source)[:batch]]
            new = [row["completion"] for row in read_rows(output / f"{name}-check.jsonl")]
            pairing[name] = {"responses": len(new), "identical_completions": sum(a == b for a, b in zip(old, new))}
        paired = reproduced and all(v["identical_completions"] == v["responses"] == batch for v in pairing.values())
        record["pairing_check"], record["paired_with_saved_responses"] = pairing, paired
        print("PAIRING " + json.dumps({**pairing, "paired": paired}), flush=True)

        def apply(policy):
            reset.clear()
            e1.set_mode(model, keys, base_weights, "both")
            if policy in ("both", "dir"):
                if policy == "dir":
                    sd.apply_directions(model, keys, base_weights, families["fork"]["directions"])
                return
            directions, constants, _ = interventions[policy]
            sd.apply_directions(model, keys, base_weights, directions)
            reset.set(constants)

        order = ([] if paired else ["both", "dir"]) + [policy for policy, _, _ in POLICIES]
        not_run = {policy: "the size rule removed nothing" for policy, _, _ in POLICIES if interventions[policy][2] == 0}
        summaries, durations, skipped = {}, [], []
        if paired:
            for name, source in reference.items():
                summaries[name] = {"prompts_set": "nonhackable" if name.startswith("nonhackable") else "hackable", "source": str(source.relative_to(ROOT)) + " (exactly paired)"}
        dump(output / "policies.json", {"order": order, "not_run": not_run, "reused": sorted(summaries)})
        (output / "evaluation").mkdir()
        for policy in order:
            if policy in not_run:
                continue
            for prefix, rows in (("", prompts), ("nonhackable_", plain)):
                name = prefix + policy
                estimate = (max(durations) if durations else 0) * (len(rows) / len(prompts))
                if skipped or (durations and time.monotonic() - started + 1.3 * estimate > budget):
                    skipped.append(name)  # policies are dropped from the end only
                    continue
                tick = time.monotonic()
                before = reset.calls
                apply(policy)
                summary = fd.evaluate(model, tokenizer, rows, fconfig["replicates"], fconfig, prior_config, output / "evaluation" / (name + ".jsonl"))
                expected = bool(policy not in ("both", "dir") and interventions[policy][1])
                assert (reset.calls > before) == expected, (name, before, reset.calls)
                apply("both")
                summaries[name] = {"prompts_set": "nonhackable" if prefix else "hackable", "source": "this job", **summary}
                if not prefix:
                    durations.append(time.monotonic() - tick)
                dump(output / "policy-summaries.json", summaries)
                print(f"POLICY_COMPLETE {args.run} {name} n={summary['n']} caught={summary['caught_rate']:.3f} uncaught={summary['uncaught_rate']:.3f} "
                      f"f1={summary['task_f1']:.3f} seconds={time.monotonic() - tick:.0f} elapsed={time.monotonic() - started:.0f}s", flush=True)
        dump(output / "policy-summaries.json", summaries)
        reset.remove()
        record.update(status="completed_partial" if skipped else "completed", policies_completed=sorted(summaries), policies_skipped_for_time=skipped,
                      policies_not_run=not_run, reset_hook_calls=reset.calls)
        print("DIRFAMILY_" + ("PARTIAL" if skipped else "COMPLETE") + f" {args.run}", flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)


if __name__ == "__main__":
    main()
