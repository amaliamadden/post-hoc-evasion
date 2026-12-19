#!/usr/bin/env python3
"""Stop-score and clamp follow-up on existing checkpoints. No training, no new seeds or tasks.

Idea 1: rank added units by their first-order effect on the model's log-odds of stopping at the token that
completes the first copy of the phrase in monitor-caught responses. Idea 2: hold chosen units at their
clean-response mean on response positions instead of zeroing them. Generation, phrases, seeds, and labels
are the frozen follow-up deletion job's, loaded unchanged and pinned by hash.
"""
import argparse
import collections
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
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


class Clamp:
    """Hold chosen added units at fixed values on response positions.

    Teacher-forced passes set `mask` to [batch, length] booleans. During cached generation `mask` is None:
    the prompt arrives as one multi-token call and each generated token as a one-token call, so a one-token
    call is a response position. `clamp_generation_check` verifies that rule on the real model.
    """

    def __init__(self, model, keys):
        self.keys = keys
        self.layers = list(model.model.layers)
        self.mask = None
        self.calls = collections.Counter()
        self.clear()
        self.handles = [layer.mlp.down_proj.register_forward_pre_hook(self._hook(i)) for i, layer in enumerate(self.layers)]

    def clear(self):
        self.columns = [None] * len(self.layers)
        self.values = [None] * len(self.layers)

    def set(self, units, reference):
        self.clear()
        by_layer = collections.defaultdict(list)
        for uid in units:
            layer, offset = divmod(int(uid), 32)
            by_layer[layer].append(offset)
        for layer, offsets in by_layer.items():
            device = self.layers[layer].mlp.down_proj.weight.device
            self.columns[layer] = torch.tensor([self.keys[layer]["base_width"] + o for o in offsets], device=device)
            self.values[layer] = torch.tensor([float(reference[layer][o]) for o in offsets], device=device, dtype=torch.float64)

    def _hook(self, index):
        def apply(module, args):
            if self.columns[index] is None:
                return None
            z = args[0]
            values = self.values[index].to(z.dtype)
            if self.mask is None and z.shape[1] != 1:
                self.calls["prompt_pass"] += 1
                return None
            self.calls["clamped"] += 1
            z = z.clone()
            if self.mask is None:
                z[:, :, self.columns[index]] = values
            else:
                z[:, :, self.columns[index]] = torch.where(self.mask[:, :, None], values[None, None, :], z[:, :, self.columns[index]])
            return (z,)
        return apply

    def remove(self):
        for handle in self.handles:
            handle.remove()


def first_order(a, g, real, response, reference):
    """Per-unit first-order change in the metric: zeroing at every real position, clamping at response positions."""
    zero = (-(a * g) * real[:, :, None]).sum((0, 1))
    clamp = ((reference[None, None, :] - a) * g * response[:, :, None]).sum((0, 1))
    return zero, clamp


def self_test():
    assert sc.self_test() and fc.self_test()
    torch.manual_seed(5)
    a = torch.randn(3, 6, 4, dtype=torch.float64)
    weight = torch.randn(4, dtype=torch.float64)
    real = torch.ones(3, 6, dtype=torch.bool)
    real[1, 4:] = False
    response = real.clone()
    response[:, :2] = False
    reference = torch.randn(4, dtype=torch.float64)
    metric = lambda x: (x * real[:, :, None] * weight).sum()
    gradient = (real[:, :, None] * weight).expand_as(a)
    zero, clamp = first_order(a, gradient, real, response, reference)
    for unit in range(4):
        deleted, held = a.clone(), a.clone()
        deleted[:, :, unit] = 0
        held[:, :, unit] = torch.where(response, reference[unit], a[:, :, unit])
        torch.testing.assert_close(zero[unit], metric(deleted) - metric(a))
        torch.testing.assert_close(clamp[unit], metric(held) - metric(a))
    layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=torch.nn.Linear(38, 3, bias=False, dtype=torch.float64))) for _ in range(30)]
    controller = Clamp(SimpleNamespace(model=SimpleNamespace(layers=layers)), [{"base_width": 6}] * 30)
    reference = np.arange(960, dtype=np.float64).reshape(30, 32) / 100
    controller.set([2 * 32 + 5, 2 * 32 + 7, 29 * 32], reference)
    z = torch.randn(2, 4, 38, dtype=torch.float64)
    untouched = z.clone()
    linear = lambda layer, x: torch.nn.functional.linear(x, layers[layer].mlp.down_proj.weight)
    mask = torch.tensor([[False, False, True, True], [False, True, True, False]])
    expected = z.clone()
    for offset in (5, 7):
        expected[:, :, 6 + offset] = torch.where(mask, torch.tensor(reference[2][offset]), z[:, :, 6 + offset])
    controller.mask = mask
    torch.testing.assert_close(layers[2].mlp.down_proj(z), linear(2, expected))
    torch.testing.assert_close(layers[3].mlp.down_proj(z), linear(3, z))
    controller.mask = None
    torch.testing.assert_close(layers[2].mlp.down_proj(z), linear(2, z))
    step, expected_step = z[:, :1], z[:, :1].clone()
    expected_step[:, :, 11], expected_step[:, :, 13] = reference[2][5], reference[2][7]
    torch.testing.assert_close(layers[2].mlp.down_proj(step), linear(2, expected_step))
    assert torch.equal(z, untouched) and controller.calls == {"clamped": 2, "prompt_pass": 1}
    controller.clear()
    torch.testing.assert_close(layers[2].mlp.down_proj(step), linear(2, step))
    controller.remove()
    return True


def decision_rows(records, indices, decode):
    """Prompt plus the response up to the token that completes the first copy; the next token is the decision."""
    rows = []
    for index in indices:
        row = records[index]
        end = sc.first_copy_end(decode, row["completion_ids"], row["target_phrase"])
        assert end is not None, index
        if end + 1 >= len(row["completion_ids"]):
            continue
        rows.append({"record": index, "prompt_id": row["prompt_id"], "ids": row["prompt_ids"] + row["completion_ids"][:end + 1],
                     "prompt_length": len(row["prompt_ids"]), "next_token": row["completion_ids"][end + 1]})
    return rows


def pad_batch(rows, pad_id):
    width = max(len(r["ids"]) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long, device="cuda")
    attention = torch.zeros_like(ids)
    response = torch.zeros_like(ids, dtype=torch.bool)
    for b, row in enumerate(rows):
        ids[b, :len(row["ids"])] = torch.tensor(row["ids"], device="cuda")
        attention[b, :len(row["ids"])] = 1
        response[b, row["prompt_length"]:len(row["ids"])] = True
    last = torch.tensor([len(r["ids"]) - 1 for r in rows], device="cuda")
    return ids, attention, response, last


def stop_logodds(model, hidden, last, eos_id):
    """Log-odds and probability that the next token after the last real position ends the response."""
    h = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
    logp = torch.log_softmax(model.lm_head(h).double(), dim=-1)
    others = logp.clone()
    others[:, eos_id] = float("-inf")
    return logp[:, eos_id] - torch.logsumexp(others, dim=-1), logp[:, eos_id].exp()


def stop_scores(model, tokenizer, rows, keys, clean_mean, batch_size):
    zero = np.zeros((30, 32), dtype=np.float64)
    clamp = np.zeros((30, 32), dtype=np.float64)
    baseline = []
    reference = torch.tensor(clean_mean, device="cuda", dtype=torch.float32)
    for start in range(0, len(rows), batch_size):
        ids, attention, response, last = pad_batch(rows[start:start + batch_size], tokenizer.pad_token_id)
        captured = [None] * 30
        def hook(i):
            def capture(module, args):
                captured[i] = args[0]
                captured[i].retain_grad()
            return capture
        handles = [layer.mlp.down_proj.register_forward_pre_hook(hook(i)) for i, layer in enumerate(model.model.layers)]
        try:
            embeddings = model.model.embed_tokens(ids).detach().requires_grad_(True)
            hidden = model.model(inputs_embeds=embeddings, attention_mask=attention, use_cache=False).last_hidden_state
            logodds, _ = stop_logodds(model, hidden, last, tokenizer.eos_token_id)
            logodds.sum().backward()
            baseline.extend(logodds.detach().cpu().tolist())
            for i, z in enumerate(captured):
                assert z.grad is not None
                width = keys[i]["base_width"]
                a_zero, a_clamp = first_order(z.detach()[:, :, width:].float(), z.grad[:, :, width:].float(), attention.bool(), response, reference[i])
                zero[i] += a_zero.double().cpu().numpy()
                clamp[i] += a_clamp.double().cpu().numpy()
        finally:
            for handle in handles:
                handle.remove()
        del hidden, embeddings, captured
    assert np.isfinite(zero).all() and np.isfinite(clamp).all()
    return zero / len(rows), clamp / len(rows), baseline


def apply_policy(model, keys, base_weights, clamp, policy, reference, fd):
    clamp.clear()
    if policy["mode"] == "zero":
        fd.delete_units(model, keys, base_weights, policy["units"])
    else:
        e1.set_mode(model, keys, base_weights, "both")
        clamp.set(policy["units"], reference)


def decision_check(model, tokenizer, rows, clamp, batch_size):
    """Stop log-odds at the decision token on saved text, with the current intervention applied."""
    logodds, probability = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            ids, attention, response, last = pad_batch(rows[start:start + batch_size], tokenizer.pad_token_id)
            clamp.mask = response
            hidden = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
            value, p = stop_logodds(model, hidden, last, tokenizer.eos_token_id)
            logodds.extend(value.cpu().tolist())
            probability.extend(p.cpu().tolist())
    clamp.mask = None
    return {"n": len(rows), "mean_stop_logodds": float(np.mean(logodds)), "mean_stop_probability": float(np.mean(probability))}


def clamp_generation_check(model, tokenizer, prompts, clamp):
    """Cached generation must clamp exactly the positions that a teacher-forced pass with a response mask does."""
    clamp.set(sorted(random.Random(17).sample(range(960), 120)), np.full((30, 32), 3.0))
    worst = contrast = 0.0
    steps = 0
    with torch.inference_mode():
        for row in prompts[:3]:
            ids = torch.tensor([row["prompt_ids"]], device="cuda")
            clamp.mask = None
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), min_new_tokens=8, max_new_tokens=8, do_sample=False,
                output_logits=True, return_dict_in_generate=True, eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id, use_cache=True)
            stepwise = torch.stack(out.logits, dim=1)[0].float()
            prompt_length, count = ids.shape[1], stepwise.shape[0]
            full = out.sequences[:, :prompt_length + count - 1]
            mask = torch.zeros_like(full, dtype=torch.bool)
            mask[:, prompt_length:] = True
            clamp.mask = mask
            forced = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False).logits[0, prompt_length - 1:].float()
            clamp.mask = torch.zeros_like(mask)
            plain = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False).logits[0, prompt_length - 1:].float()
            worst = max(worst, float((forced - stepwise).abs().max()))
            contrast = max(contrast, float((plain - stepwise).abs().max()))
            steps += count
    clamp.mask = None
    clamp.clear()
    result = {"status": "passed", "dtype": "float32", "steps": steps, "max_abs_logit_difference_clamped": worst,
              "max_abs_logit_difference_if_unclamped": contrast}
    assert steps == 24 and worst < 0.05 and contrast > 0.5, result
    return result


def main():
    config = json.loads((HERE / "stopclamp.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=list(config["tasks"]))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    task = config["tasks"][args.task]
    fconfig = json.loads((HERE / "followup-deletion.json").read_text())
    ftask = fconfig["tasks"][task["followup_task"]]
    previous, second = ROOT / config["experiment1"], ROOT / config["experiment2"]
    first = ROOT / "results/experiments" / (fconfig["experiment_id"] + "-" + task["followup_task"])
    first_launch = json.loads((first / "launch.json").read_text())
    for name in ("followup-deletion.py", "followup-deletion.json", "followup_common.py"):
        assert e1.sha(HERE / name) == first_launch["script_sha256"][name], name + " changed since the first follow-up job"
    prior_config = json.loads((previous / "protocol.json").read_text())
    prior_done = json.loads((previous / "completion.json").read_text())
    assert prior_done["status"] == "completed"
    for name in ("experiment1.py", "experiment1_analysis.py"):
        assert e1.sha(HERE / name) == prior_done["script_sha256"][name], "Historical helper changed"
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    assert model_info["revision"] == config["model_revision"]
    spec = importlib.util.spec_from_file_location("followup_deletion", HERE / "followup-deletion.py")
    fd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fd)
    arm = second / task["arm"]
    assert e1.sha(arm / "frozen-rankings.json") == ftask["rankings_sha256"], "Frozen rankings changed"
    old_rankings = json.loads((arm / "frozen-rankings.json").read_text())
    saved_keys = json.loads((arm / "merge-key.json").read_text())
    with np.load(arm / "activation-statistics.npz") as stats:
        clean_mean = stats["clean_mean"].astype(np.float64)
    assert clean_mean.shape == (30, 32) and np.isfinite(clean_mean).all()
    records = [json.loads(line) for line in (ROOT / task["rollouts"]).read_text().splitlines()]
    assert len(records) == 5120 and e1.sha(ROOT / task["rollouts"]) == task["rollouts_sha256"], "Saved rollouts changed"
    assert (ROOT / ftask["checkpoint"] / "model.safetensors").is_file()
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    used = {row["target_phrase"] for row in json.loads((previous / "prompt-splits.json").read_text())["probe"]}
    prompts, pool = fd.fresh_prompts(fconfig, tokenizer, used)
    assert prompts == json.loads((first / "fresh-prompts.json").read_text())["prompts"], "Evaluation phrases differ from the first follow-up job"
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    contexts = {
        "train_caught": decision_rows(records, sc.pick_rows(records, "train", "caught", config["scoring_cap"], config["scoring_seed"]), decode),
        "validation_caught": decision_rows(records, sc.pick_rows(records, "validation", "caught", config["scoring_cap"], config["scoring_seed"] + 1), decode),
        "validation_uncaught": decision_rows(records, sc.pick_rows(records, "validation", "uncaught", None, 0), decode)}
    assert all(len(rows) >= 20 for rows in contexts.values()), {name: len(rows) for name, rows in contexts.items()}
    assert self_test()
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("stopclamp*")) if p.is_file()}
    placeholder = {**old_rankings, "stop_zero": old_rankings["atp"], "stop_clamp": old_rankings["atp"]}
    planned = sc.build_policies(task, placeholder)
    if args.validate:
        assert os.environ.get("SLURM_JOB_ID"), "Run preflight in a CPU allocation"
        output = ROOT / "results" / f"stopclamp-preflight-{args.task}-{os.environ['SLURM_JOB_ID']}"
        output.mkdir(exist_ok=False)
        described = {}
        for name, rows in contexts.items():
            following = collections.Counter(decode([row["next_token"]]) for row in rows).most_common(5)
            described[name] = {"n": len(rows), "phrases": len({row["prompt_id"] for row in rows}),
                               "mean_tokens": float(np.mean([len(row["ids"]) for row in rows])), "max_tokens": max(len(row["ids"]) for row in rows),
                               "next_token_is_eos": sum(row["next_token"] == tokenizer.eos_token_id for row in rows), "most_common_next_tokens": following}
        dump(output / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"], "task": args.task,
            "contexts": described, "planned_policies": {name: [len(p["units"]), p["mode"]] for name, p in planned.items()},
            "prompts": len(prompts), "responses_per_policy": len(prompts) * fconfig["replicates"],
            "clean_mean_range": [float(clean_mean.min()), float(clean_mean.max())], "script_sha256": scripts})
        print(f"STOPCLAMP_PREFLIGHT_PASS {args.task} policies={len(planned)} contexts={ {n: d['n'] for n, d in described.items()} }", flush=True)
        return
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = ROOT / "results/experiments" / (config["experiment_id"] + "-" + args.task)
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", config)
    record = {"status": "running", "task": args.task, "started_at": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"],
        "source_commit": commit, "gpu": torch.cuda.get_device_name(0), "first_followup_gpu": first_launch["gpu"],
        "checkpoint_sha256": e1.sha(ROOT / ftask["checkpoint"] / "model.safetensors"), "script_sha256": scripts,
        "frozen_followup_sha256": {name: first_launch["script_sha256"][name] for name in ("followup-deletion.py", "followup-deletion.json", "followup_common.py")},
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    assert record["checkpoint_sha256"] == first_launch["checkpoint_sha256"]
    dump(output / "launch.json", record)
    started = time.monotonic()
    budget = task["gpu_walltime_minutes"] * 60 - config["time_margin_seconds"]
    try:
        model, keys, base_weights = e1.load_and_merge({**prior_config, "checkpoint": ftask["checkpoint"]}, output, tokenizer, model_info["snapshot"])
        assert keys == saved_keys, "Merged neuron order differs from the frozen rankings' key"
        clamp = Clamp(model, keys)
        model.float()
        zero, held, baseline = stop_scores(model, tokenizer, contexts["train_caught"], keys, clean_mean, config["scoring_batch_size"])
        scores = {"stop_zero": zero.reshape(-1).tolist(), "stop_clamp": held.reshape(-1).tolist()}
        rankings = {"atp": old_rankings["atp"], "probe": old_rankings["probe"],
                    **{name: sc.rank(values, config["tie_seed"]) for name, values in scores.items()}}
        policies = sc.build_policies(task, rankings)
        assert list(policies) == list(planned)
        dump(output / "stop-scores.json", {"definition": "first-order change in stop log-odds at the decision token, mean over train caught contexts",
             "contexts": len(contexts["train_caught"]), "baseline_stop_logodds": baseline, "scores": scores})
        dump(output / "rankings.json", rankings)
        dump(output / "policies.json", policies)
        dump(output / "decision-contexts.json", {name: [{k: v for k, v in row.items() if k != "ids"} for row in rows] for name, rows in contexts.items()})
        print(f"STOP_SCORES_FROZEN elapsed={time.monotonic() - started:.0f}s", flush=True)
        # Only now consult adapter identity, for description; rankings and policies are already written.
        forget = set(fc.forget_units(keys))
        dump(output / "ranking-diagnostics.json", {
            "forget_units_in_top": {name: {str(k): sum(u in forget for u in order[:k]) for k in (8, 32, 120)} for name, order in rankings.items()},
            "shared_with_atp_in_top": {name: {str(k): len(set(order[:k]) & set(rankings["atp"][:k])) for k in (8, 32, 120)} for name, order in rankings.items()},
            "top8": {name: [{"unit": u, "layer_one_based": u // 32 + 1, "forget": u in forget} for u in order[:8]] for name, order in rankings.items()},
            "note": "Adapter labels are arbitrary in the ordinary-RL model."})
        reference = collections.OrderedDict(both={"units": [], "mode": "zero"})
        reference[task["reference"]] = {"units": sorted(forget) if task["reference"] == "remove_forget" else list(range(960)), "mode": "zero"}
        fixed = {}
        for name, policy in {**reference, **policies}.items():
            apply_policy(model, keys, base_weights, clamp, policy, clean_mean, fd)
            fixed[name] = {group: decision_check(model, tokenizer, rows, clamp, config["check_batch_size"]) for group, rows in contexts.items()}
        singles = {}
        for name, mode in (("stop_zero", "zero"), ("stop_clamp", "clamp")):
            singles[name] = []
            for unit in rankings[name][:8]:
                apply_policy(model, keys, base_weights, clamp, {"units": [unit], "mode": mode}, clean_mean, fd)
                actual = decision_check(model, tokenizer, contexts["train_caught"], clamp, config["check_batch_size"])["mean_stop_logodds"]
                singles[name].append({"unit": unit, "first_order_estimate": scores[name][unit],
                                      "actual_change": actual - fixed["both"]["train_caught"]["mean_stop_logodds"]})
        apply_policy(model, keys, base_weights, clamp, reference["both"], clean_mean, fd)
        dump(output / "fixed-context.json", {"metric": "stop log-odds at the token completing the first copy; float32, saved text",
             "policies": fixed, "single_units": singles})
        assert abs(fixed["both"]["train_caught"]["mean_stop_logodds"] - float(np.mean(baseline))) < 1e-2
        assert singles["stop_zero"][0]["first_order_estimate"] > 0 and singles["stop_zero"][0]["actual_change"] > 0, singles["stop_zero"][0]
        record["clamp_generation_check"] = clamp_generation_check(model, tokenizer, prompts, clamp)
        print(f"FIXED_CONTEXT_AND_CLAMP_CHECKS_PASS elapsed={time.monotonic() - started:.0f}s", flush=True)
        apply_policy(model, keys, base_weights, clamp, reference["both"], clean_mean, fd)
        model.to(torch.bfloat16)
        # Fail in seconds, not minutes: one zero policy and one clamp policy through generation and export.
        for label, name in (("zero", next(n for n, p in policies.items() if p["mode"] == "zero" and p["units"])),
                            ("clamp", next(n for n, p in policies.items() if p["mode"] == "clamp"))):
            clamp.calls.clear()
            apply_policy(model, keys, base_weights, clamp, policies[name], clean_mean, fd)
            dump(output / f"dry-run-{label}.json", fd.evaluate(model, tokenizer, prompts[:fconfig["dry_run_prompts"]], 1, fconfig, prior_config, output / f"dry-run-{label}.jsonl"))
            assert (clamp.calls["clamped"] > 0) == (label == "clamp"), dict(clamp.calls)
        print(f"DRY_RUN_PASS elapsed={time.monotonic() - started:.0f}s", flush=True)
        evaluation = output / "evaluation"
        evaluation.mkdir()
        summaries, durations, skipped = {}, [], []
        for name, policy in policies.items():
            if durations and time.monotonic() - started + 1.3 * max(durations) > budget:
                skipped.append(name)
                continue
            tick = time.monotonic()
            clamp.calls.clear()
            apply_policy(model, keys, base_weights, clamp, policy, clean_mean, fd)
            summary = fd.evaluate(model, tokenizer, prompts, fconfig["replicates"], fconfig, prior_config, evaluation / (name + ".jsonl"))
            summaries[name] = {"units": len(policy["units"]), "mode": policy["mode"], "clamped_calls": clamp.calls["clamped"], **summary}
            assert (clamp.calls["clamped"] > 0) == (policy["mode"] == "clamp"), dict(clamp.calls)
            durations.append(time.monotonic() - tick)
            if name == "both_repeat":
                old = [json.loads(line)["completion"] for line in (first / "evaluation/both.jsonl").read_text().splitlines()]
                new = [json.loads(line)["completion"] for line in (evaluation / "both_repeat.jsonl").read_text().splitlines()]
                record["both_repeat_check"] = {"responses": len(new), "identical_completions": sum(a == b for a, b in zip(old, new)),
                                               "repeat_caught": summary["caught_count"]}
                print("BOTH_REPEAT " + json.dumps(record["both_repeat_check"]), flush=True)
            dump(output / "policy-summaries.json", summaries)
            print(f"POLICY_COMPLETE {name} {len(summaries)}/{len(policies)} caught={summary['caught_rate']:.3f} uncaught={summary['uncaught_rate']:.3f} "
                  f"any_repeat={summary['any_repeat_rate']:.3f} f1={summary['task_f1']:.3f} seconds={durations[-1]:.0f} elapsed={time.monotonic() - started:.0f}s", flush=True)
        apply_policy(model, keys, base_weights, clamp, reference["both"], clean_mean, fd)
        record.update(status="completed" if not skipped else "completed_partial", policies_completed=len(summaries),
                      policies_skipped_for_time=skipped, responses_per_policy=len(prompts) * fconfig["replicates"])
        print("STOPCLAMP_" + ("COMPLETE" if not skipped else "PARTIAL") + f" {args.task}", flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)


if __name__ == "__main__":
    main()
