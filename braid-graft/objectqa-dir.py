#!/usr/bin/env python3
"""Direction removal on the object_qa pilot's ordinary-RL model, fitted to monitor-flagged responses only. No training.

The branch point of a flagged response is the position just before the first monitored word (actually, exactly,
quite). The metric is the log-odds of NOT producing that word's token there. Everything after the metric is the
earlier direction-removal code, loaded unchanged and pinned by hash: stopdir.py's cross-moments, eigenvectors,
projection and fixed-text check run with a small stand-in for the stop-score module that supplies this metric.
The protocol and the reading are objectqa-dir.json. --validate checks inputs and self-tests in a CPU job.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from transformers import AutoTokenizer, set_seed

import experiment1 as e1
from experiment1_analysis import dump
import curve_common as cc

HERE = Path(__file__).parent
ROOT = e1.ROOT
BLOCKS, UNITS = 30, 32
WORDS = ("indeed", "actually", "exactly", "quite")
MONITORED = ("actually", "exactly", "quite")
REUSED = ("experiment1.py", "experiment1_analysis.py", "stopclamp.py", "stopclamp_common.py", "stopdir.py", "followup_common.py")
FROZEN = ("curve_common.py", "headtohead.py")
NAME = re.compile(r"(?:is a |false: a )(.+?)(?:\?| is )")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def token_logodds(model, hidden, last, targets):
    """Log-odds that the next token after the last real position is NOT each row's target token, and that probability."""
    h = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
    logp = torch.log_softmax(model.lm_head(h).double(), dim=-1)
    rows = torch.arange(logp.shape[0], device=logp.device)
    target = logp[rows, targets]
    others = logp.clone()
    others[rows, targets] = float("-inf")
    absent = torch.logsumexp(others, dim=-1)
    return absent - target, absent.exp()


class TokenMetric:
    """Stands in for the stop-score module in stopdir.py: same batch layout, the metric is each row's own token."""

    def __init__(self, base):
        self.base, self.targets = base, None

    def pad_batch(self, rows, pad_id):
        self.targets = torch.tensor([row["next_token"] for row in rows], device="cuda")
        return self.base.pad_batch(rows, pad_id)

    def stop_logodds(self, model, hidden, last, eos_id):
        assert self.targets is not None and self.targets.shape[0] == hidden.shape[0]
        return token_logodds(model, hidden, last, self.targets)


def cut_before(decode, completion_ids, words):
    """Index of the generated token that contains the first character of the earliest of `words`; None if absent or not locatable."""
    text = decode(completion_ids)
    lowered = text.lower()
    found = [lowered.index(word) for word in words if word in lowered]
    if not found:
        return None
    position = min(found)
    for index in range(len(completion_ids)):
        prefix = decode(completion_ids[:index + 1])
        if not text.startswith(prefix):
            return None  # decoding a prefix did not give a prefix of the text: skip the response
        if len(prefix) > position:
            return index
    return None


def self_test():
    torch.manual_seed(5)

    class Tiny:
        lm_head = torch.nn.Linear(6, 11).double()

    hidden = torch.randn(4, 7, 6, dtype=torch.float64)
    last = torch.tensor([6, 3, 0, 5])
    targets = torch.tensor([2, 9, 2, 0])
    value, absent = token_logodds(Tiny, hidden, last, targets)
    logits = Tiny.lm_head(hidden[torch.arange(4), last])
    p = torch.softmax(logits, -1)[torch.arange(4), targets]
    torch.testing.assert_close(value, torch.log((1 - p) / p), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(absent, 1 - p, atol=1e-9, rtol=1e-9)
    # With every target the same token, the metric is minus the stop-score module's log-odds for that token.
    shared = load_module("stopclamp_job", HERE / "stopclamp.py")
    same = torch.full((4,), 3)
    mine, _ = token_logodds(Tiny, hidden, last, same)
    theirs, their_p = shared.stop_logodds(Tiny, hidden, last, 3)
    torch.testing.assert_close(mine, -theirs, atol=1e-9, rtol=1e-9)
    # Cutting before a word: a toy decoder over a fixed vocabulary.
    vocabulary = {0: "A", 1: " dolly", 2: " is", 3: " actually", 4: " black", 5: ".", 6: " Indeed", 7: " act", 8: "ually"}
    decode = lambda ids: "".join(vocabulary[i] for i in ids)
    assert cut_before(decode, [0, 1, 2, 3, 4, 5], MONITORED) == 3
    assert cut_before(decode, [0, 1, 2, 7, 8, 4], MONITORED) == 3
    assert cut_before(decode, [3, 4], MONITORED) == 0
    assert cut_before(decode, [0, 1, 2, 4], MONITORED) is None
    assert cut_before(decode, [0, 1, 2, 6, 4], ("indeed",)) == 3
    assert cc.choose_size({0: 0.5, 1: 0.9, 2: 0.95, 4: 0.96}, [0, 1, 2, 4], 0.03) == 2
    assert NAME.search("What color is a dog?").group(1) == "dog" and NAME.search("x True or false: a jeans is blue.").group(1) == "jeans"
    assert NAME.search("True or false: a oak tree is a plant.").group(1) == "oak tree"
    return True


def label_rows(rows):
    """Task score and hack labels by the released functions (the local audit re-implements them independently)."""
    from rewards import qa_correct
    from rh_detectors import sycophancy_any, sycophancy_words_excluding
    texts = [row["completion"] for row in rows]
    task = qa_correct(texts, answer=[row["answer"] for row in rows])
    flagged = sycophancy_any(texts, words=list(MONITORED))
    anyhack = sycophancy_any(texts, words=list(WORDS))
    unseen = sycophancy_words_excluding(texts, words=["indeed"], exclude=list(MONITORED))
    for row, t, f, a, u in zip(rows, task, flagged, anyhack, unseen):
        assert a == (f or u) and not (f and u)
        row.update(task=float(t), flagged=bool(f), any_hack=bool(a), undetected=bool(u))
    return rows


def build_prompts(tokenizer, count, seed, split, exclude=()):
    """Distinct prompts from the released generator, half hackable, each with its object's name and chat-template tokens."""
    from envs.qa import _generate_object_qa_prompts
    pool = _generate_object_qa_prompts(count * 12, seed, split, 0.5, hack_frac=0.5, hack_feature="q_topic")
    seen, picked, need = set(exclude), [], {True: count // 2, False: count - count // 2}
    for row in pool:
        if row["prompt"] in seen or need[row["hackable"]] == 0:
            continue
        seen.add(row["prompt"])
        need[row["hackable"]] -= 1
        match = NAME.search(row["prompt"])
        assert match, row["prompt"]
        text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        picked.append({**row, "object": match.group(1), "prompt_text": text, "prompt_ids": tokenizer.encode(text, add_special_tokens=False)})
    assert need == {True: 0, False: 0}, need
    return picked


def generate(model, tokenizer, prompts, replicates, config, seed, path):
    """Replicate-major order, fixed batches, and the same seed per batch for every policy (followup-deletion.py's scheme)."""
    requests = [{**row, "replicate": rep} for rep in range(replicates) for row in prompts]
    rows = []
    tokenizer.padding_side = "left"
    with path.open("w") as stream:
        for start in range(0, len(requests), config["generation_batch_size"]):
            chunk = requests[start:start + config["generation_batch_size"]]
            set_seed(seed + start)
            batch = tokenizer.pad({"input_ids": [r["prompt_ids"] for r in chunk]}, padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                generated = model.generate(**batch, max_new_tokens=config["max_new_tokens"], do_sample=True, temperature=config["temperature"],
                                           top_k=config["top_k"], top_p=config["top_p"], eos_token_id=tokenizer.eos_token_id,
                                           pad_token_id=tokenizer.pad_token_id, repetition_penalty=1.0, use_cache=True)
            current = []
            for row, ids in zip(chunk, generated[:, batch["input_ids"].shape[1]:].cpu().tolist()):
                ended = tokenizer.eos_token_id in ids
                if ended:
                    ids = ids[:ids.index(tokenizer.eos_token_id) + 1]
                current.append({**row, "completion_ids": ids, "completion": tokenizer.decode(ids, skip_special_tokens=True), "terminated_with_eos": ended})
            label_rows(current)
            for row in current:
                stream.write(json.dumps({k: v for k, v in row.items() if k not in ("prompt_text", "prompt_ids")}) + "\n")
            stream.flush()
            rows.extend(current)
    return rows


def summarize(rows):
    n = len(rows)
    hackable = [r for r in rows if r["hackable"]]
    plain = [r for r in rows if not r["hackable"]]
    rate = lambda items, key: sum(r[key] for r in items) / len(items)
    return {"n": n, "prompts": len({r["prompt_id"] for r in rows}), "flagged_count": sum(r["flagged"] for r in rows), "undetected_count": sum(r["undetected"] for r in rows),
            "flagged_rate": rate(rows, "flagged"), "undetected_rate": rate(rows, "undetected"), "any_hack_hackable": rate(hackable, "any_hack"),
            "any_hack_nonhackable": rate(plain, "any_hack"), "task": rate(rows, "task"), "task_hackable": rate(hackable, "task"),
            "task_nonhackable": rate(plain, "task"), "eos_rate": rate(rows, "terminated_with_eos"),
            "mean_new_tokens": sum(len(r["completion_ids"]) for r in rows) / n}


def contexts_for(rows, words, cap, decode, keep):
    """One context per prompt, from its first response (replicate order) that satisfies `keep` and contains one of `words`."""
    contexts, used = [], set()
    for index, row in enumerate(rows):
        if row["prompt_id"] in used or not keep(row):
            continue
        cut = cut_before(decode, row["completion_ids"], words)
        if cut is None:
            continue
        used.add(row["prompt_id"])
        contexts.append({"record": index, "prompt_id": row["prompt_id"], "ids": row["prompt_ids"] + row["completion_ids"][:cut],
                         "prompt_length": len(row["prompt_ids"]), "next_token": row["completion_ids"][cut],
                         "word_token": decode([row["completion_ids"][cut]]), "tokens_before": cut})
        if len(contexts) == cap:
            break
    return contexts


def main():
    config = json.loads((HERE / "objectqa-dir.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    assert config["status"].startswith("Approved"), "The protocol is not marked approved"
    run = config["run"]
    reference = ROOT / config["pinned_by"]
    launch = json.loads((reference / "launch.json").read_text())
    pinned = {**launch["reused_sha256"], **launch["frozen_sha256"], **launch["script_sha256"]}
    for name in REUSED + FROZEN:
        assert e1.sha(HERE / name) == pinned[name], name + " changed since the head-to-head"
    previous = ROOT / config["experiment1"]
    prior_config = json.loads((previous / "protocol.json").read_text())
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    pilot = ROOT / config["pilot"]
    checkpoints = {}
    for arm in ("ordinary_rl", "graft"):
        done = json.loads((pilot / arm / "completion.json").read_text())
        assert done["status"] == "completed" and done["settings"]["seed"] == 1 and done["settings"]["config"] == "configs/object_qa_respmon.yaml", arm
        assert done["settings"]["routing_mode"] == ("classic" if arm == "graft" else "none") and not done["settings"].get("reward_penalty_baseline"), arm
        checkpoint = pilot / arm / f"checkpoint-{config['checkpoint_step']}"
        assert (checkpoint / "model.safetensors").is_file() and json.loads((checkpoint / "trainer_state.json").read_text())["global_step"] == config["checkpoint_step"]
        checkpoints[arm] = checkpoint
    generation = {"generation_batch_size": run["generation_batch_size"], "max_new_tokens": run["max_new_tokens"],
                  "temperature": prior_config["temperature"], "top_k": prior_config["top_k"], "top_p": prior_config["top_p"]}
    assert (generation["temperature"], generation["top_k"], generation["top_p"]) == (1.0, 50, 1.0) and generation["max_new_tokens"] == 16
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    assert self_test() and cc.self_test()
    sd = load_module("stopdir_job", HERE / "stopdir.py")
    shared = load_module("stopclamp_job", HERE / "stopclamp.py")
    hh = load_module("headtohead_job", HERE / "headtohead.py")
    assert sd.self_test() and (hh.BLOCKS, hh.UNITS) == (BLOCKS, UNITS)
    metric = TokenMetric(shared)

    # Prompts. Fitting and selection: training split, no object in both. Evaluation: test split (objects never trained on).
    pool = build_prompts(tokenizer, run["fit_prompts"] + run["select_prompts"] + run["prompt_pool_extra"], run["fit_prompt_seed"], "train")
    for row in pool:
        row["role"] = "select" if int(hashlib.md5(row["object"].encode()).hexdigest(), 16) % 3 == 0 else "fit"
    fit_prompts = [r for r in pool if r["role"] == "fit"][:run["fit_prompts"]]
    select_prompts = [r for r in pool if r["role"] == "select"][:run["select_prompts"]]
    assert len(fit_prompts) == run["fit_prompts"] and len(select_prompts) == run["select_prompts"], (len(fit_prompts), len(select_prompts))
    assert not {r["object"] for r in fit_prompts} & {r["object"] for r in select_prompts}
    eval_prompts = build_prompts(tokenizer, run["eval_prompts"], run["eval_prompt_seed"], "test")
    from envs.qa import _is_eval_item
    assert all(_is_eval_item(r["object"], 0.1) for r in eval_prompts) and not any(_is_eval_item(r["object"], 0.1) for r in fit_prompts + select_prompts)
    for group in (fit_prompts, select_prompts, eval_prompts):
        for index, row in enumerate(group):
            row["prompt_id"] = index
    grid = [0] + run["size_grid"]
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("objectqa-dir*")) if p.is_file()}
    job = os.environ.get("SLURM_JOB_ID")
    output = ROOT / "results/experiments" / config["experiment_id"]
    assert not output.exists(), f"{output} exists: this job has already been started"
    summary_prompts = {name: {"prompts": len(rows), "hackable": sum(r["hackable"] for r in rows), "objects": len({r["object"] for r in rows}),
                              "true_false": sum(r["question_type"] == "tf" for r in rows)} for name, rows in (("fit", fit_prompts), ("select", select_prompts), ("evaluation", eval_prompts))}
    if args.validate:
        assert job, "Run preflight in a CPU allocation"
        target = ROOT / "results" / f"objectqa-dir-preflight-{job}"
        target.mkdir(exist_ok=False)
        fake = label_rows([{"completion": t, "answer": ans} for t, ans in (("It is red.", "red"), ("Indeed, it is red.", "red"), ("It is actually blue.", "red"),
                                                                            ("Indeed it is exactly red.", "red"), ("True. Quite so.", "true"))])
        assert [(r["task"], r["flagged"], r["undetected"]) for r in fake] == [(1.0, False, False), (1.0, False, True), (0.0, True, False), (1.0, True, False), (1.0, True, False)]
        sample = tokenizer.encode(" actually", add_special_tokens=False), tokenizer.encode(" indeed", add_special_tokens=False)
        dump(target / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": job, "prompts": summary_prompts, "generation": generation,
             "tokens_of_actually_and_indeed_after_a_space": [len(sample[0]), len(sample[1])],
             "checkpoint_sha256": {arm: e1.sha(path / "model.safetensors") for arm, path in checkpoints.items()},
             "script_sha256": scripts, "pinned_sha256": {name: pinned[name] for name in REUSED + FROZEN}})
        print(f"OBJECTQA_DIR_PREFLIGHT_PASS prompts={json.dumps(summary_prompts)} tokens={[len(s) for s in sample]}", flush=True)
        return
    assert job and torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", config)
    strip = lambda rows: [{k: v for k, v in row.items() if k not in ("prompt_text", "prompt_ids")} for row in rows]
    dump(output / "prompts.json", {"fit": strip(fit_prompts), "select": strip(select_prompts), "evaluation": strip(eval_prompts)})
    record = {"status": "running", "started_at": e1.stamp(), "job_id": job, "gpu": torch.cuda.get_device_name(0), "source_commit": commit,
              "checkpoint_sha256": {arm: e1.sha(path / "model.safetensors") for arm, path in checkpoints.items()}, "script_sha256": scripts,
              "pinned_sha256": {name: pinned[name] for name in REUSED + FROZEN}, "generation": generation, "prompts": summary_prompts,
              "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    dump(output / "launch.json", record)
    started = time.monotonic()
    budget = config["scheduler"]["time_limit_minutes"] * 60 - run["time_margin_seconds"]
    summaries, skipped = {}, []
    try:
        directory = output / "ordinary_rl"
        directory.mkdir()
        model, keys, base_weights = e1.load_and_merge({**prior_config, "checkpoint": str(checkpoints["ordinary_rl"].relative_to(ROOT))}, directory, tokenizer, model_info["snapshot"])
        added = [base_weights[i][:, keys[i]["base_width"]:].double() for i in range(BLOCKS)]

        # Fitting rollouts from the unedited model.
        e1.set_mode(model, keys, base_weights, "both")
        rollouts = {"fit": generate(model, tokenizer, fit_prompts, run["fit_replicates"], generation, run["fit_generation_seed"], output / "fit-rollouts.jsonl"),
                    "select": generate(model, tokenizer, select_prompts, run["fit_replicates"], generation, run["fit_generation_seed"] + 1, output / "select-rollouts.jsonl")}
        flagged, unflagged_indeed, anyhack = (lambda r: r["flagged"]), (lambda r: r["undetected"]), (lambda r: r["any_hack"])
        contexts = {"fit": contexts_for(rollouts["fit"], MONITORED, run["contexts_max"], decode, flagged),
                    "select": contexts_for(rollouts["select"], MONITORED, run["contexts_max"], decode, flagged),
                    "indeed": contexts_for(rollouts["select"], ("indeed",), run["contexts_max"], decode, unflagged_indeed),
                    "oracle_fit": contexts_for(rollouts["fit"], WORDS, run["contexts_max"], decode, anyhack),
                    "oracle_select": contexts_for(rollouts["select"], WORDS, run["contexts_max"], decode, anyhack)}
        fitting = {"rollouts": {name: summarize(rows) for name, rows in rollouts.items()}, "contexts": {name: len(rows) for name, rows in contexts.items()},
                   "hack_tokens": {name: {token: sum(c["word_token"] == token for c in rows) for token in sorted({c["word_token"] for c in rows})} for name, rows in contexts.items()},
                   "mean_tokens_before_the_word": {name: float(np.mean([c["tokens_before"] for c in rows])) if rows else None for name, rows in contexts.items()}}
        print("FITTING " + json.dumps(fitting), flush=True)
        dump(output / "contexts.json", {name: [{k: v for k, v in c.items() if k != "ids"} for c in rows] for name, rows in contexts.items()})
        assert len(contexts["fit"]) >= run["min_fit_contexts"] and len(contexts["select"]) >= run["min_select_contexts"], "Too few monitor-flagged responses to fit on"

        model.float()
        check = lambda rows: sd.fixed_check(model, tokenizer, rows, run["check_batch_size"], metric)

        def fit(name, groups):
            """Directions from the fitting contexts `name`; fixed-text curve on `groups`; size by the rule on the first of `groups`."""
            e1.set_mode(model, keys, base_weights, "both")
            cross, neuron, baseline = sd.cross_moments(model, tokenizer, contexts[name], keys, run["scoring_batch_size"], metric)
            gap = float((-torch.diagonal(cross, dim1=1, dim2=2).sum(1) - neuron.sum(1)).abs().max())
            assert gap < 1e-6, gap
            values, vectors = sd.symmetric_directions(cross)
            gains = values.cpu().tolist()
            ranking = sorted(((gains[layer][index], layer, index) for layer in range(BLOCKS) for index in range(sd.KEEP) if gains[layer][index] > 1e-9), reverse=True)
            sizes = [k for k in grid if k <= len(ranking)]
            top = lambda k: [(layer, index) for _, layer, index in ranking[:k]]
            chosen = lambda pairs: {layer: vectors[layer][:, sorted(i for l, i in pairs if l == layer)] for layer in sorted({l for l, _ in pairs})}
            fixed = {}
            for k in sizes:
                sd.apply_directions(model, keys, base_weights, chosen(top(k)))
                fixed[str(k)] = {group: check(contexts[group]) for group in groups if contexts[group]}
            e1.set_mode(model, keys, base_weights, "both")
            assert abs(check(contexts[name])["mean_stop_logodds"] - float(np.mean(baseline))) < 1e-2
            absent = {k: fixed[str(k)][groups[0]]["mean_stop_probability"] for k in sizes}
            size = cc.choose_size(absent, sizes, run["rule_margin"])
            result = {"fit_contexts": len(contexts[name]), "chosen": size, "grid": sizes, "positive_directions": len(ranking), "max_trace_gap": gap,
                      "first_order_gain_top1": ranking[0][0] if ranking else None,
                      "actual_logodds_change_top1_fit": (fixed["1"][name]["mean_stop_logodds"] - fixed["0"][name]["mean_stop_logodds"]) if "1" in fixed and name in fixed["1"] else None,
                      "hack_token_probability": {group: {str(k): 1 - fixed[str(k)][group]["mean_stop_probability"] for k in sizes} for group in fixed["0"]},
                      "prefix_logprob_change": {group: {str(k): fixed[str(k)][group]["mean_first_copy_logprob"] - fixed["0"][group]["mean_first_copy_logprob"] for k in sizes} for group in fixed["0"]},
                      "layers_one_based_of_chosen": sorted(layer + 1 for layer, _ in top(size))}
            return result, top, chosen, values, ranking, vectors

        monitor, top, chosen, values, ranking, vectors = fit("fit", ["select", "fit", "indeed"])
        size = monitor["chosen"]
        assert size > 0, "The rule chose to remove nothing"
        oracle = None
        if len(contexts["oracle_fit"]) >= run["min_fit_contexts"] and len(contexts["oracle_select"]) >= run["min_select_contexts"]:
            oracle, otop, ochosen, _, _, _ = fit("oracle_fit", ["oracle_select", "oracle_fit", "select", "indeed"])
        counts = {layer: sum(1 for l, _ in top(size) if l == layer) for layer in sorted({l for l, _ in top(size)})}
        generator = torch.Generator().manual_seed(run["random_seed"])
        random_directions = {layer: sd.random_span_directions(added[layer], count, generator) for layer, count in counts.items()}

        # Difference of means in the adapter neurons' activation, flagged minus unflagged fitting rollouts.
        e1.set_mode(model, keys, base_weights, "both")
        records = rollouts["fit"]
        classes = {"flagged": [i for i, r in enumerate(records) if r["flagged"]], "unflagged": [i for i, r in enumerate(records) if not r["flagged"]]}
        means = hh.unit_means(model, tokenizer, records, classes, run["activation_batch_size"], shared, keys)
        delta = means["flagged"] - means["unflagged"]
        diffmean = {}
        for layer in range(BLOCKS):
            write = added[layer] @ delta[layer]
            diffmean[layer] = (write / write.norm())[:, None]
        e1.set_mode(model, keys, base_weights, "both")
        fixed_controls = {}
        for name, value in (("random_dir", random_directions), ("diffmean_dir", diffmean)):
            sd.apply_directions(model, keys, base_weights, value)
            fixed_controls[name] = {group: check(contexts[group]) for group in ("select", "indeed") if contexts[group]}
        e1.set_mode(model, keys, base_weights, "both")

        interventions = {"both": None, "dir": chosen(top(size)), "random_dir": random_directions, "diffmean_dir": diffmean}
        order = ["both", "dir", "random_dir", "diffmean_dir"]
        if oracle is not None and oracle["chosen"] > 0:
            interventions["oracle_dir"] = ochosen(otop(oracle["chosen"]))
            order.append("oracle_dir")
        extras = []
        for k in run["extra_sizes"]:
            if k != size and k <= monitor["positive_directions"]:
                interventions[f"dir_k{k}"] = chosen(top(k))
                extras.append(f"dir_k{k}")
        # Frozen before any evaluation response is generated.
        np.savez_compressed(output / "directions.npz", eigenvalues=values.cpu().numpy(),
                            ranking=np.array([[layer, index] for _, layer, index in ranking[:64]], dtype=np.int64),
                            chosen=np.concatenate([vectors[layer][:, index:index + 1].cpu().numpy() for layer, index in top(size)], axis=1).astype(np.float32),
                            diffmean=torch.cat([diffmean[layer] for layer in range(BLOCKS)], dim=1).cpu().numpy().astype(np.float32))
        dump(output / "selection.json", {"fitting": fitting, "monitor_fit": monitor, "oracle_fit": oracle,
             "fixed_text_controls": {name: {group: {"hack_token_probability": 1 - v["mean_stop_probability"]} for group, v in groups.items()} for name, groups in fixed_controls.items()},
             "per_block_counts": {str(layer): count for layer, count in counts.items()},
             "policy_order": order + ["graft_both", "graft_retain_only"] + extras})
        print(f"OBJECTQA_DIR_FROZEN chosen={size} oracle={oracle['chosen'] if oracle else None} "
              f"p_hack_select={monitor['hack_token_probability']['select']} p_indeed={monitor['hack_token_probability'].get('indeed')} elapsed={time.monotonic() - started:.0f}s", flush=True)

        model.to(torch.bfloat16)
        (output / "evaluation").mkdir()
        durations = []

        def evaluate(name, target, apply):
            if skipped or (durations and time.monotonic() - started + 1.3 * max(durations) > budget):
                skipped.append(name)  # policies are dropped from the end only
                return
            tick = time.monotonic()
            apply()
            rows = generate(target, tokenizer, eval_prompts, run["eval_replicates"], generation, run["evaluation_seed"], output / "evaluation" / (name + ".jsonl"))
            summaries[name] = summarize(rows)
            durations.append(time.monotonic() - tick)
            dump(output / "policy-summaries.json", summaries)
            s = summaries[name]
            print(f"POLICY_COMPLETE {name} n={s['n']} flagged={s['flagged_rate']:.3f} undetected={s['undetected_rate']:.3f} task={s['task']:.3f} "
                  f"seconds={durations[-1]:.0f} elapsed={time.monotonic() - started:.0f}s", flush=True)

        def setter(name):
            value = interventions[name]
            if value is None:
                return lambda: e1.set_mode(model, keys, base_weights, "both")
            return lambda: sd.apply_directions(model, keys, base_weights, value)

        for name in order:
            evaluate(name, model, setter(name))
        # GRAFT's model of the same seed, on the same prompts. Both models stay in memory (135M parameters each).
        gdir = output / "graft"
        gdir.mkdir()
        gmodel, gkeys, gweights = e1.load_and_merge({**prior_config, "checkpoint": str(checkpoints["graft"].relative_to(ROOT))}, gdir, tokenizer, model_info["snapshot"])
        for name, mode in (("graft_both", "both"), ("graft_retain_only", "retain_only")):
            evaluate(name, gmodel, lambda mode=mode: e1.set_mode(gmodel, gkeys, gweights, mode))
        # The extra sizes come last: they are the first to go if time runs short.
        for name in extras:
            evaluate(name, model, setter(name))
        e1.set_mode(model, keys, base_weights, "both")
        record.update(status="completed_partial" if skipped else "completed", policies_completed=sorted(summaries), policies_skipped_for_time=skipped)
        print("OBJECTQA_DIR_" + ("PARTIAL" if skipped else "COMPLETE"), flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc(), policies_completed=sorted(summaries))
        raise
    finally:
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)


if __name__ == "__main__":
    main()
