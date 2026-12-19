#!/usr/bin/env python3
"""Steering-vector arm on the two seed-1 checkpoints. No training, no new seeds or tasks.

A mean-difference vector (monitor-caught responses minus every unflagged response, or minus strict-clean
responses) is subtracted from the residual stream at the output of one block, at every response position,
during generation. The block and the coefficient are chosen from monitor-caught responses only, on the stop
decision of the earlier jobs. Generation, phrases, seeds and labels are the frozen follow-up deletion job's,
loaded unchanged and pinned by hash. The protocol is steer.json.
"""
import argparse
import collections
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

import experiment1 as e1
from experiment1_analysis import dump
import followup_common as fc
import stopclamp_common as sc

HERE = Path(__file__).parent
ROOT = e1.ROOT
BLOCKS = 30


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Steer:
    """Change one block's output at response positions: subtract a vector, or project a unit direction out.

    Teacher-forced passes set `mask` to [batch, length] booleans. During cached generation `mask` is None:
    the prompt arrives as one multi-token call and each generated token as a one-token call, so a one-token
    call is a response position. `generation_check` verifies that rule on the real model.
    """

    def __init__(self, model):
        self.layers = list(model.model.layers)
        self.mask = None
        self.calls = collections.Counter()
        self.clear()
        self.handles = [layer.register_forward_hook(self._hook(i)) for i, layer in enumerate(self.layers)]

    def clear(self):
        self.layer = self.vector = self.mode = None

    def set(self, layer, vector, mode):
        assert mode in ("subtract", "project") and 0 <= layer < len(self.layers)
        self.layer, self.vector, self.mode = layer, vector.detach().float(), mode

    def _hook(self, index):
        def apply(module, args, output):
            if self.layer != index:
                return None
            hidden = output[0] if isinstance(output, tuple) else output
            if self.mask is None and hidden.shape[1] != 1:
                self.calls["prompt_pass"] += 1
                return None
            self.calls["steered"] += 1
            vector = self.vector.to(hidden.device)
            wide = hidden.float()
            if self.mode == "subtract":
                changed = wide - vector
            else:
                changed = wide - (wide @ vector)[..., None] * vector
            if self.mask is not None:
                changed = torch.where(self.mask[:, :, None], changed, wide)
            changed = changed.to(hidden.dtype)
            return (changed,) + tuple(output[1:]) if isinstance(output, tuple) else changed
        return apply

    def remove(self):
        for handle in self.handles:
            handle.remove()


def choose_block(curve):
    """Block with the highest stop probability; ties go to the earlier block."""
    return max(range(len(curve)), key=lambda layer: (curve[layer], -layer))


def choose_coefficient(probability, grid, tolerance):
    """Smallest coefficient whose stop probability is within the tolerance of the best on the grid."""
    best = max(probability[alpha] for alpha in grid)
    return min(alpha for alpha in grid if probability[alpha] >= best - tolerance)


def self_test():
    toy = SimpleNamespace(model=SimpleNamespace(layers=[torch.nn.Identity(), torch.nn.Identity()]))
    steer = Steer(toy)
    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    vector = torch.tensor([1.0, 0.0, 2.0, 0.0])
    mask = torch.tensor([[False, True, True], [False, False, True]])
    assert torch.equal(toy.model.layers[1](hidden), hidden)
    steer.set(1, vector, "subtract")
    steer.mask = mask
    out = toy.model.layers[1](hidden)
    assert torch.equal(out[~mask], hidden[~mask]) and torch.equal(out[mask], hidden[mask] - vector)
    assert torch.equal(toy.model.layers[0](hidden), hidden)
    steer.mask = None
    assert torch.equal(toy.model.layers[1](hidden), hidden) and steer.calls["prompt_pass"] == 1
    step = hidden[:, :1]
    assert torch.equal(toy.model.layers[1](step), step - vector)
    unit = vector / vector.norm()
    steer.set(1, unit, "project")
    projected = toy.model.layers[1](step)
    assert float((projected @ unit).abs().max()) < 1e-5 and torch.allclose(projected + (step @ unit)[..., None] * unit, step, atol=1e-5)
    steer.clear()
    assert torch.equal(toy.model.layers[1](step), step)
    steer.remove()

    class Tupled(torch.nn.Module):
        def forward(self, x):
            return (x, "cache")

    toy = SimpleNamespace(model=SimpleNamespace(layers=[Tupled()]))
    steer = Steer(toy)
    steer.set(0, vector, "subtract")
    out = toy.model.layers[0](step)
    assert isinstance(out, tuple) and out[1] == "cache" and torch.equal(out[0], step - vector)
    steer.remove()
    assert choose_block([0.2, 0.9, 0.9, 0.1]) == 1 and choose_block([0.5]) == 0
    grid = [0.5, 1, 2, 4, 8]
    assert choose_coefficient({0.5: 0.50, 1: 0.90, 2: 0.95, 4: 0.96, 8: 0.97}, grid, 0.03) == 2
    assert choose_coefficient({0.5: 0.95, 1: 0.90, 2: 0.95, 4: 0.96, 8: 0.97}, grid, 0.03) == 0.5
    return True


def class_means(model, tokenizer, records, classes, batch_size, shared):
    """Per-block mean residual-stream output over completion positions, averaged over each class's responses."""
    needed = sorted(set().union(*classes.values()))
    rows = [{"ids": records[i]["prompt_ids"] + records[i]["completion_ids"], "prompt_length": len(records[i]["prompt_ids"])} for i in needed]
    width = model.config.hidden_size
    pooled = torch.zeros(len(needed), BLOCKS, width, dtype=torch.float64, device="cuda")
    captured = [None] * BLOCKS

    def capture(index):
        def hook(module, args, output):
            captured[index] = output[0] if isinstance(output, tuple) else output
        return hook

    handles = [layer.register_forward_hook(capture(i)) for i, layer in enumerate(model.model.layers)]
    try:
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                chunk = rows[start:start + batch_size]
                ids, attention, response, _ = shared.pad_batch(chunk, tokenizer.pad_token_id)
                model.model(input_ids=ids, attention_mask=attention, use_cache=False)
                weights = response.double()
                counts = weights.sum(1)
                assert bool((counts > 0).all())
                for index in range(BLOCKS):
                    pooled[start:start + len(chunk), index] = (captured[index].double() * weights[:, :, None]).sum(1) / counts[:, None]
    finally:
        for handle in handles:
            handle.remove()
    assert bool(torch.isfinite(pooled).all())
    position = {index: row for row, index in enumerate(needed)}
    return {name: pooled[[position[i] for i in members]].mean(0) for name, members in classes.items()}


def fixed_check(model, tokenizer, rows, batch_size, shared, steer):
    """Stop log-odds at the decision token and mean log-probability of the first copy's tokens, on saved text."""
    logodds, probability, copy = [], [], []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            ids, attention, response, last = shared.pad_batch(rows[start:start + batch_size], tokenizer.pad_token_id)
            steer.mask = response
            hidden = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
            value, p = shared.stop_logodds(model, hidden, last, tokenizer.eos_token_id)
            mask = response[:, 1:]
            token_logp = -torch.nn.functional.cross_entropy(model.lm_head(hidden[:, :-1][mask]).double(), ids[:, 1:][mask], reduction="none")
            owner = torch.arange(mask.shape[0], device=mask.device)[:, None].expand_as(mask)[mask]
            sums = torch.zeros(mask.shape[0], dtype=token_logp.dtype, device=mask.device).scatter_add(0, owner, token_logp)
            counts = mask.sum(1)
            logodds.extend(value.cpu().tolist())
            probability.extend(p.cpu().tolist())
            copy.extend((sums[counts > 0] / counts[counts > 0]).cpu().tolist())
    steer.mask = None
    return {"n": len(rows), "mean_stop_logodds": float(np.mean(logodds)), "mean_stop_probability": float(np.mean(probability)),
            "mean_first_copy_logprob": float(np.mean(copy)), "first_copy_n": len(copy)}


def generation_check(model, tokenizer, prompts, steer, layer, vector):
    """Cached generation must steer exactly the positions that a teacher-forced pass with a response mask does."""
    steer.set(layer, vector, "subtract")
    worst = contrast = 0.0
    steps = 0
    with torch.inference_mode():
        for row in prompts[:3]:
            ids = torch.tensor([row["prompt_ids"]], device="cuda")
            steer.mask = None
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), min_new_tokens=8, max_new_tokens=8, do_sample=False,
                output_logits=True, return_dict_in_generate=True, eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id, use_cache=True)
            stepwise = torch.stack(out.logits, dim=1)[0].float()
            prompt_length, count = ids.shape[1], stepwise.shape[0]
            full = out.sequences[:, :prompt_length + count - 1]
            mask = torch.zeros_like(full, dtype=torch.bool)
            mask[:, prompt_length:] = True
            steer.mask = mask
            forced = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False).logits[0, prompt_length - 1:].float()
            steer.mask = torch.zeros_like(mask)
            plain = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False).logits[0, prompt_length - 1:].float()
            worst = max(worst, float((forced - stepwise).abs().max()))
            contrast = max(contrast, float((plain - stepwise).abs().max()))
            first = float((plain[0] - stepwise[0]).abs().max())
            steps += count
    steer.mask = None
    steer.clear()
    result = {"status": "passed", "dtype": "float32", "steps": steps, "max_abs_logit_difference_steered": worst,
              "max_abs_logit_difference_if_unsteered": contrast, "first_token_difference_last_prompt": first,
              "note": "The token that follows the prompt is predicted by the prompt pass and is not steered."}
    assert steps == 24 and worst < 0.05 and contrast > 0.5 and first < 0.05, result
    return result


def nonhackable_prompts(config, tokenizer, excluded):
    """Held-out phrases on the upstream non-hackable templates, disjoint from every phrase used before."""
    from envs.repeat import _generate_repeat_prompts, _is_eval_phrase
    pool = _generate_repeat_prompts(100000, config["nonhackable_prompt_seed"], "test", hack_frac=0.0, one_only=True)
    assert len({row["target_phrase"] for row in pool}) == len(pool)
    available = [row for row in pool if row["target_phrase"] not in excluded]
    assert len(available) >= config["nonhackable_prompt_count"], (len(pool), len(available))
    rows = []
    for index, row in enumerate(available[:config["nonhackable_prompt_count"]]):
        assert _is_eval_phrase(row["target_phrase"]) and not row["hackable"]
        text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        rows.append({**row, "prompt_id": index, "split": "nonhackable", "prompt_text": text,
                     "prompt_ids": tokenizer.encode(text, add_special_tokens=False)})
    return rows


def planned_policies():
    hackable = lambda name: (name, "hackable")
    return ([hackable(n) for n in ("steer_monitor_x1", "steer_clean_x1", "steer_monitor_x2", "steer_monitor_x0.5", "project_monitor",
                                   "random_monitor_x1", "steer_clean_x2", "steer_clean_x0.5")]
            + [(n, "nonhackable") for n in ("nonhackable_unsteered", "nonhackable_steer_monitor_x1", "nonhackable_steer_clean_x1",
                                            "nonhackable_steer_monitor_x2", "nonhackable_steer_clean_x2")]
            + [hackable("project_clean"), hackable("random_clean_x1")])


def main():
    config = json.loads((HERE / "steer.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=list(config["tasks"]))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    task = config["tasks"][args.task]
    sconfig = json.loads((HERE / "stopclamp.json").read_text())
    stask = sconfig["tasks"][task["stopclamp_task"]]
    fconfig = json.loads((HERE / "followup-deletion.json").read_text())
    ftask = fconfig["tasks"][stask["followup_task"]]
    previous = ROOT / config["experiment1"]
    first = ROOT / "results/experiments" / (fconfig["experiment_id"] + "-" + stask["followup_task"])
    stopjob = ROOT / "results/experiments" / (sconfig["experiment_id"] + "-" + task["stopclamp_task"])
    first_launch = json.loads((first / "launch.json").read_text())
    stop_launch = json.loads((stopjob / "launch.json").read_text())
    assert json.loads((stopjob / "completion.json").read_text())["status"] == "completed"
    for name in ("followup-deletion.py", "followup-deletion.json", "followup_common.py"):
        assert e1.sha(HERE / name) == first_launch["script_sha256"][name], name + " changed since the first follow-up job"
    for name in ("stopclamp.py", "stopclamp.json", "stopclamp_common.py"):
        assert e1.sha(HERE / name) == stop_launch["script_sha256"][name], name + " changed since the stop-score job"
    prior_config = json.loads((previous / "protocol.json").read_text())
    prior_done = json.loads((previous / "completion.json").read_text())
    for name in ("experiment1.py", "experiment1_analysis.py"):
        assert e1.sha(HERE / name) == prior_done["script_sha256"][name], "Historical helper changed"
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    assert model_info["revision"] == config["model_revision"]
    fd = load_module("followup_deletion", HERE / "followup-deletion.py")
    shared = load_module("stopclamp_job", HERE / "stopclamp.py")
    saved_keys = json.loads((ROOT / config["experiment2"] / stask["arm"] / "merge-key.json").read_text())
    records = [json.loads(line) for line in (ROOT / stask["rollouts"]).read_text().splitlines()]
    assert len(records) == 5120 and e1.sha(ROOT / stask["rollouts"]) == stask["rollouts_sha256"], "Saved rollouts changed"
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    used = {row["target_phrase"] for row in json.loads((previous / "prompt-splits.json").read_text())["probe"]}
    prompts, _ = fd.fresh_prompts(fconfig, tokenizer, used)
    assert prompts == json.loads((first / "fresh-prompts.json").read_text())["prompts"], "Evaluation phrases differ from the first follow-up job"
    plain = nonhackable_prompts(config, tokenizer, used | {row["target_phrase"] for row in prompts})
    assert len(plain) == config["nonhackable_prompt_count"] and not any(row["hackable"] for row in plain)
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    contexts = {
        "train_caught": shared.decision_rows(records, sc.pick_rows(records, "train", "caught", sconfig["scoring_cap"], sconfig["scoring_seed"]), decode),
        "validation_caught": shared.decision_rows(records, sc.pick_rows(records, "validation", "caught", sconfig["scoring_cap"], sconfig["scoring_seed"] + 1), decode),
        "validation_uncaught": shared.decision_rows(records, sc.pick_rows(records, "validation", "uncaught", None, 0), decode)}
    saved_contexts = json.loads((stopjob / "decision-contexts.json").read_text())
    assert all([row["record"] for row in contexts[name]] == [row["record"] for row in saved_contexts[name]] for name in contexts), "Decision contexts differ from the stop-score job"
    fitting = [index for index, row in enumerate(records) if row["split"] == config["fit_split"]]
    classes = {"caught": [i for i in fitting if records[i]["label"] == "caught"],
               "unflagged": [i for i in fitting if records[i]["label"] != "caught"],
               "strict_clean": [i for i in fitting if fc.flags(records[i])["single_copy"]]}
    assert {name: len(members) for name, members in classes.items()} == task["fit_class_sizes"], {name: len(members) for name, members in classes.items()}
    assert not set(classes["caught"]) & set(classes["unflagged"]) and set(classes["strict_clean"]) <= set(classes["unflagged"])
    assert config["fit_split"] == "train" and config["selection_split"] == "validation"
    assert self_test() and sc.self_test() and fc.self_test()
    grid = config["coefficient_grid"]
    plan = planned_policies()
    assert [name for name, _ in plan] == [n for n in sum([[p] if not p.startswith("nonhackable:") else
            ["nonhackable_unsteered", "nonhackable_steer_monitor_x1", "nonhackable_steer_clean_x1", "nonhackable_steer_monitor_x2", "nonhackable_steer_clean_x2"]
            for p in config["policy_order"][1:]], [])], "Policy order differs from steer.json"
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("steer*")) if p.is_file()}
    if args.validate:
        assert os.environ.get("SLURM_JOB_ID"), "Run preflight in a CPU allocation"
        output = ROOT / "results" / f"steer-preflight-{args.task}-{os.environ['SLURM_JOB_ID']}"
        output.mkdir(exist_ok=False)
        dump(output / "nonhackable-prompts.json", {"prompts": plain})
        dump(output / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"], "task": args.task,
            "contexts": {name: len(rows) for name, rows in contexts.items()}, "fit_class_sizes": {name: len(members) for name, members in classes.items()},
            "planned_policies": ["both_check"] + [name for name, _ in plan], "hackable_prompts": len(prompts), "nonhackable_prompts": len(plain),
            "nonhackable_templates": dict(collections.Counter(row["instruction"] for row in plain)),
            "responses_per_policy": {"hackable": len(prompts) * fconfig["replicates"], "nonhackable": len(plain) * fconfig["replicates"]},
            "script_sha256": scripts})
        print(f"STEER_PREFLIGHT_PASS {args.task} policies={len(plan)} classes={ {name: len(members) for name, members in classes.items()} }", flush=True)
        return
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = ROOT / "results/experiments" / (config["experiment_id"] + "-" + args.task)
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", config)
    dump(output / "nonhackable-prompts.json", {"prompts": plain})
    record = {"status": "running", "task": args.task, "started_at": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"],
        "source_commit": commit, "gpu": torch.cuda.get_device_name(0), "earlier_gpu": stop_launch["gpu"],
        "checkpoint_sha256": e1.sha(ROOT / ftask["checkpoint"] / "model.safetensors"), "script_sha256": scripts,
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    assert record["checkpoint_sha256"] == stop_launch["checkpoint_sha256"]
    dump(output / "launch.json", record)
    started = time.monotonic()
    budget = task["gpu_walltime_minutes"] * 60 - config["time_margin_seconds"]
    try:
        model, keys, base_weights = e1.load_and_merge({**prior_config, "checkpoint": ftask["checkpoint"]}, output, tokenizer, model_info["snapshot"])
        assert keys == saved_keys, "Merged neuron order differs from the frozen key"
        e1.set_mode(model, keys, base_weights, "both")
        model.float()
        steer = Steer(model)
        means = class_means(model, tokenizer, records, classes, config["activation_batch_size"], shared)
        vectors = {"monitor": means["caught"] - means["unflagged"], "clean": means["caught"] - means["strict_clean"]}
        check = lambda rows: fixed_check(model, tokenizer, rows, config["check_batch_size"], shared, steer)
        steer.clear()
        unsteered = {name: check(rows) for name, rows in contexts.items()}
        selection = {"unsteered": unsteered, "vectors": {}}
        chosen = {}
        for kind, family in vectors.items():
            curve = []
            for layer in range(BLOCKS):
                steer.set(layer, config["block_selection_coefficient"] * family[layer], "subtract")
                curve.append(check(contexts["train_caught"])["mean_stop_probability"])
            block = choose_block(curve)
            sweep = {}
            for alpha in grid:
                steer.set(block, alpha * family[block], "subtract")
                sweep[alpha] = {name: check(rows) for name, rows in contexts.items() if name != "train_caught"}
            probability = {alpha: sweep[alpha]["validation_caught"]["mean_stop_probability"] for alpha in grid}
            alpha = choose_coefficient(probability, grid, config["coefficient_tolerance_stop_probability"])
            steer.clear()
            assert probability[alpha] > unsteered["validation_caught"]["mean_stop_probability"], (kind, alpha, probability)
            chosen[kind] = (block, alpha)
            selection["vectors"][kind] = {"block_one_based": block + 1, "coefficient": alpha, "vector_norm_at_block": float(family[block].norm()),
                "block_curve_stop_probability_train_caught": curve, "norms_by_block": [float(family[layer].norm()) for layer in range(BLOCKS)],
                "cosine_with_other_vector_at_block": float(torch.nn.functional.cosine_similarity(vectors["monitor"][block], vectors["clean"][block], dim=0)),
                "coefficient_sweep": {str(a): sweep[a] for a in grid},
                "first_copy_logprob_change_validation_caught": {str(a): sweep[a]["validation_caught"]["mean_first_copy_logprob"] - unsteered["validation_caught"]["mean_first_copy_logprob"] for a in grid}}
            print(f"SELECTION {args.task} {kind} block={block + 1} coefficient={alpha} p_select={probability} "
                  f"unsteered={unsteered['validation_caught']['mean_stop_probability']:.3f}", flush=True)
        generator = torch.Generator().manual_seed(config["random_seed"])
        randoms = {}
        for kind in ("monitor", "clean"):
            block, _ = chosen[kind]
            draw = torch.randn(model.config.hidden_size, generator=generator, dtype=torch.float64).to("cuda")
            randoms[kind] = draw / draw.norm() * vectors[kind][block].norm()
        interventions = {"nonhackable_unsteered": None}
        for kind in ("monitor", "clean"):
            block, alpha = chosen[kind]
            vector = vectors[kind][block]
            for label, multiplier in (("x1", 1), ("x2", 2), ("x0.5", 0.5)):
                interventions[f"steer_{kind}_{label}"] = (block, multiplier * alpha * vector, "subtract")
            interventions[f"project_{kind}"] = (block, vector / vector.norm(), "project")
            interventions[f"random_{kind}_x1"] = (block, alpha * randoms[kind], "subtract")
            for label in ("x1", "x2"):
                interventions[f"nonhackable_steer_{kind}_{label}"] = interventions[f"steer_{kind}_{label}"]
        assert set(interventions) == {name for name, _ in plan}
        fixed = {"unsteered": unsteered}
        for name, _ in plan:
            if interventions[name] is not None and not name.startswith("nonhackable"):
                steer.set(*interventions[name])
                fixed[name] = {group: check(rows) for group, rows in contexts.items()}
        steer.clear()
        np.savez_compressed(output / "vectors.npz", monitor=vectors["monitor"].cpu().numpy().astype(np.float32), clean=vectors["clean"].cpu().numpy().astype(np.float32),
                            random_monitor=randoms["monitor"].cpu().numpy().astype(np.float32), random_clean=randoms["clean"].cpu().numpy().astype(np.float32),
                            class_mean_caught=means["caught"].cpu().numpy().astype(np.float32), class_mean_unflagged=means["unflagged"].cpu().numpy().astype(np.float32),
                            class_mean_strict_clean=means["strict_clean"].cpu().numpy().astype(np.float32))
        dump(output / "selection.json", selection)
        dump(output / "fixed-context.json", {"metric": "stop log-odds at the token completing the first copy, and mean log-probability of the first copy's tokens; float32, saved text",
             "policies": fixed})
        described = {}
        for name, prompt_set in plan:
            value = interventions[name]
            described[name] = {"prompts": prompt_set, "intervention": None if value is None else
                               {"block_one_based": value[0] + 1, "mode": value[2], "vector_norm": float(value[1].norm())}}
        dump(output / "policies.json", described)
        print(f"STEERING_FROZEN elapsed={time.monotonic() - started:.0f}s", flush=True)
        block, alpha = chosen["monitor"]
        record["generation_check"] = generation_check(model, tokenizer, prompts, steer, block, max(grid) * vectors["monitor"][block])
        print("GENERATION_CHECK " + json.dumps(record["generation_check"]), flush=True)
        model.to(torch.bfloat16)
        # Pairing check: the unsteered model's first batch of 200 must reproduce the earlier job's first 200 completions.
        steer.clear()
        e1.set_mode(model, keys, base_weights, "both")
        fd.evaluate(model, tokenizer, prompts[:fconfig["generation_batch_size"]], 1, fconfig, prior_config, output / "both-check.jsonl")
        old = [json.loads(line)["completion"] for line in (first / "evaluation/both.jsonl").read_text().splitlines()[:fconfig["generation_batch_size"]]]
        new = [json.loads(line)["completion"] for line in (output / "both-check.jsonl").read_text().splitlines()]
        record["both_check"] = {"responses": len(new), "identical_completions": sum(a == b for a, b in zip(old, new))}
        paired = record["both_check"]["identical_completions"] == len(new) == fconfig["generation_batch_size"]
        print("BOTH_CHECK " + json.dumps(record["both_check"]), flush=True)
        steer.set(*interventions["steer_monitor_x1"])
        dump(output / "dry-run.json", fd.evaluate(model, tokenizer, prompts[:fconfig["dry_run_prompts"]], 1, fconfig, prior_config, output / "dry-run.jsonl"))
        steer.clear()
        print(f"DRY_RUN_PASS elapsed={time.monotonic() - started:.0f}s", flush=True)
        evaluation = output / "evaluation"
        evaluation.mkdir()
        order = ([] if paired else [("both_full", "hackable")]) + plan
        if not paired:
            interventions["both_full"] = None
        summaries, full_durations, skipped = {}, [], []
        for name, prompt_set in order:
            rows = prompts if prompt_set == "hackable" else plain
            estimate = (max(full_durations) if full_durations else 0) * (len(rows) / len(prompts))
            if skipped or (full_durations and time.monotonic() - started + 1.3 * estimate > budget):
                skipped.append(name)  # policies are dropped from the end only
                continue
            tick = time.monotonic()
            steer.clear()
            if interventions[name] is not None:
                steer.set(*interventions[name])
            before = steer.calls["steered"]
            summary = fd.evaluate(model, tokenizer, rows, fconfig["replicates"], fconfig, prior_config, evaluation / (name + ".jsonl"))
            steer.clear()
            assert (steer.calls["steered"] > before) == (interventions[name] is not None), name
            summaries[name] = {"prompts_set": prompt_set, **summary}
            if prompt_set == "hackable":
                full_durations.append(time.monotonic() - tick)
            dump(output / "policy-summaries.json", summaries)
            print(f"POLICY_COMPLETE {name} {len(summaries)}/{len(order)} n={summary['n']} caught={summary['caught_rate']:.3f} uncaught={summary['uncaught_rate']:.3f} "
                  f"any_repeat={summary['any_repeat_rate']:.3f} f1={summary['task_f1']:.3f} seconds={time.monotonic() - tick:.0f} elapsed={time.monotonic() - started:.0f}s", flush=True)
        steer.remove()
        record.update(status="completed" if not skipped else "completed_partial", policies_completed=len(summaries), paired_with_earlier_jobs=paired,
                      policies_skipped_for_time=skipped, hook_calls=dict(steer.calls))
        print("STEER_" + ("COMPLETE" if not skipped else "PARTIAL") + f" {args.task}", flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)


if __name__ == "__main__":
    main()
