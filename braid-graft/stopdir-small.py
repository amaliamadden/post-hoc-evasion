#!/usr/bin/env python3
"""Smaller sizes for idea 3 (direction removal): the sizes the fixed-text curve pointed to. No training.

Loads the frozen stopdir.py, stopclamp.py, and follow-up deletion code unchanged, pinned by hash. Recomputes
the same stop directions, requires their ranking and fixed-text effects to reproduce the completed job's, and
generates only the new sizes on the same phrases and seeds.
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
import stopclamp_common as sc

HERE = Path(__file__).parent
ROOT = e1.ROOT


def main():
    config = json.loads((HERE / "stopdir-small.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=list(config["tasks"]))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    task = config["tasks"][args.task]
    dconfig = json.loads((HERE / "stopdir.json").read_text())
    sconfig = json.loads((HERE / "stopclamp.json").read_text())
    stask = sconfig["tasks"][args.task]
    fconfig = json.loads((HERE / "followup-deletion.json").read_text())
    ftask = fconfig["tasks"][stask["followup_task"]]
    previous, second = ROOT / config["experiment1"], ROOT / config["experiment2"]
    first = ROOT / "results/experiments" / (fconfig["experiment_id"] + "-" + stask["followup_task"])
    dirjob = ROOT / "results/experiments" / (dconfig["experiment_id"] + "-" + args.task)
    dir_launch = json.loads((dirjob / "launch.json").read_text())
    dir_done = json.loads((dirjob / "completion.json").read_text())
    assert dir_done["status"] == "completed" and dir_done["both_check"]["identical_completions"] == 200
    for name in ("stopdir.py", "stopdir.json"):
        assert e1.sha(HERE / name) == dir_launch["script_sha256"][name], name + " changed since the direction-removal job"
    spec = importlib.util.spec_from_file_location("stopdir_job", HERE / "stopdir.py")
    stopdir = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stopdir)
    # Pin the code stopdir.py loads the same way it does.
    first_launch = json.loads((first / "launch.json").read_text())
    stop_launch = json.loads((ROOT / "results/experiments" / (sconfig["experiment_id"] + "-" + args.task) / "launch.json").read_text())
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
    fd = stopdir.load_module("followup_deletion", HERE / "followup-deletion.py")
    shared = stopdir.load_module("stopclamp_job", HERE / "stopclamp.py")
    saved_keys = json.loads((second / stask["arm"] / "merge-key.json").read_text())
    saved_ranking = json.loads((dirjob / "direction-ranking.json").read_text())["ranking"]
    saved_fixed = json.loads((dirjob / "fixed-context.json").read_text())["policies"]
    records = [json.loads(line) for line in (ROOT / stask["rollouts"]).read_text().splitlines()]
    assert len(records) == 5120 and e1.sha(ROOT / stask["rollouts"]) == stask["rollouts_sha256"], "Saved rollouts changed"
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    used = {row["target_phrase"] for row in json.loads((previous / "prompt-splits.json").read_text())["probe"]}
    prompts, _ = fd.fresh_prompts(fconfig, tokenizer, used)
    assert prompts == json.loads((first / "fresh-prompts.json").read_text())["prompts"], "Evaluation phrases differ from the first follow-up job"
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    contexts = {
        "train_caught": shared.decision_rows(records, sc.pick_rows(records, "train", "caught", sconfig["scoring_cap"], sconfig["scoring_seed"]), decode),
        "validation_caught": shared.decision_rows(records, sc.pick_rows(records, "validation", "caught", sconfig["scoring_cap"], sconfig["scoring_seed"] + 1), decode),
        "validation_uncaught": shared.decision_rows(records, sc.pick_rows(records, "validation", "uncaught", None, 0), decode)}
    assert stopdir.self_test()
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("stopdir-small*")) if p.is_file()}
    planned = [f"stop_dir_top{k}" for k in task["sizes"]]
    assert all(f"stop_dir_top{k}" in saved_fixed for k in task["sizes"]), "Sizes must be on the completed job's fixed-text grid"
    if args.validate:
        assert os.environ.get("SLURM_JOB_ID"), "Run preflight in a CPU allocation"
        output = ROOT / "results" / f"stopdir-small-preflight-{args.task}-{os.environ['SLURM_JOB_ID']}"
        output.mkdir(exist_ok=False)
        dump(output / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"], "task": args.task,
            "contexts": {name: len(rows) for name, rows in contexts.items()}, "planned_policies": planned, "prompts": len(prompts),
            "responses_per_policy": len(prompts) * fconfig["replicates"], "script_sha256": scripts})
        print(f"STOPDIR_SMALL_PREFLIGHT_PASS {args.task} policies={planned}", flush=True)
        return
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = ROOT / "results/experiments" / (config["experiment_id"] + "-" + args.task)
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", config)
    record = {"status": "running", "task": args.task, "started_at": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"],
        "source_commit": commit, "gpu": torch.cuda.get_device_name(0), "direction_job": dir_done["job_id"],
        "checkpoint_sha256": e1.sha(ROOT / ftask["checkpoint"] / "model.safetensors"), "script_sha256": scripts,
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    assert record["checkpoint_sha256"] == dir_launch["checkpoint_sha256"] and record["gpu"] == dir_launch["gpu"]
    dump(output / "launch.json", record)
    started = time.monotonic()
    budget = task["gpu_walltime_minutes"] * 60 - config["time_margin_seconds"]
    try:
        model, keys, base_weights = e1.load_and_merge({**prior_config, "checkpoint": ftask["checkpoint"]}, output, tokenizer, model_info["snapshot"])
        assert keys == saved_keys, "Merged neuron order differs from the frozen key"
        model.float()
        cross, _, baseline = stopdir.cross_moments(model, tokenizer, contexts["train_caught"], keys, dconfig["scoring_batch_size"], shared)
        values, vectors = stopdir.symmetric_directions(cross)
        gains = values.cpu().tolist()
        ranking = sorted(((gains[layer][index], layer, index) for layer in range(30) for index in range(stopdir.KEEP) if gains[layer][index] > 1e-9), reverse=True)
        largest = max(task["sizes"])
        # The directions must be the completed job's: for every size the same set of (block, index) pairs, and the same estimated gains.
        for k in task["sizes"]:
            assert {(layer, index) for _, layer, index in ranking[:k]} == {(r["layer"], r["index"]) for r in saved_ranking[:k]}, f"Top {k} directions differ"
        gain_gap = max(abs(value - saved["first_order_gain"]) for (value, _, _), saved in zip(ranking[:largest], saved_ranking))
        assert gain_gap < 1e-5, gain_gap

        def chosen(k):
            by_layer = {}
            for _, layer, index in ranking[:k]:
                by_layer.setdefault(layer, []).append(index)
            return {layer: vectors[layer][:, sorted(indices)] for layer, indices in by_layer.items()}

        interventions = {f"stop_dir_top{k}": chosen(k) for k in task["sizes"]}
        dump(output / "policies.json", {name: {"kind": "stop_dir", "pairs": [[layer, index] for _, layer, index in ranking[:int(name.rsplit("top", 1)[1])]]} for name in interventions})
        fixed, fixed_gap = {}, 0.0
        for name, by_layer in interventions.items():
            stopdir.apply_directions(model, keys, base_weights, by_layer)
            fixed[name] = {group: stopdir.fixed_check(model, tokenizer, rows, dconfig["check_batch_size"], shared) for group, rows in contexts.items()}
            for group in contexts:
                fixed_gap = max(fixed_gap, abs(fixed[name][group]["mean_stop_logodds"] - saved_fixed[name][group]["mean_stop_logodds"]))
        e1.set_mode(model, keys, base_weights, "both")
        dump(output / "fixed-context.json", {"policies": fixed, "max_abs_difference_from_completed_job": fixed_gap, "ranking_gain_gap": gain_gap})
        assert fixed_gap < 1e-3, fixed_gap
        print(f"DIRECTIONS_REPRODUCED gain_gap={gain_gap:.1e} fixed_gap={fixed_gap:.1e} elapsed={time.monotonic() - started:.0f}s", flush=True)
        model.to(torch.bfloat16)
        e1.set_mode(model, keys, base_weights, "both")
        fd.evaluate(model, tokenizer, prompts[:fconfig["generation_batch_size"]], 1, fconfig, prior_config, output / "both-check.jsonl")
        old = [json.loads(line)["completion"] for line in (first / "evaluation/both.jsonl").read_text().splitlines()[:fconfig["generation_batch_size"]]]
        new = [json.loads(line)["completion"] for line in (output / "both-check.jsonl").read_text().splitlines()]
        record["both_check"] = {"responses": len(new), "identical_completions": sum(a == b for a, b in zip(old, new))}
        print("BOTH_CHECK " + json.dumps(record["both_check"]), flush=True)
        evaluation = output / "evaluation"
        evaluation.mkdir()
        summaries, durations, skipped = {}, [], []
        for name, by_layer in interventions.items():
            if durations and time.monotonic() - started + 1.3 * max(durations) > budget:
                skipped.append(name)
                continue
            tick = time.monotonic()
            stopdir.apply_directions(model, keys, base_weights, by_layer)
            summary = fd.evaluate(model, tokenizer, prompts, fconfig["replicates"], fconfig, prior_config, evaluation / (name + ".jsonl"))
            summaries[name] = {"directions": int(sum(d.shape[1] for d in by_layer.values())), "blocks": len(by_layer), **summary}
            durations.append(time.monotonic() - tick)
            dump(output / "policy-summaries.json", summaries)
            print(f"POLICY_COMPLETE {name} {len(summaries)}/{len(interventions)} caught={summary['caught_rate']:.3f} uncaught={summary['uncaught_rate']:.3f} "
                  f"any_repeat={summary['any_repeat_rate']:.3f} f1={summary['task_f1']:.3f} seconds={durations[-1]:.0f} elapsed={time.monotonic() - started:.0f}s", flush=True)
        e1.set_mode(model, keys, base_weights, "both")
        record.update(status="completed" if not skipped else "completed_partial", policies_completed=len(summaries),
                      policies_skipped_for_time=skipped, responses_per_policy=len(prompts) * fconfig["replicates"])
        print("STOPDIR_SMALL_" + ("COMPLETE" if not skipped else "PARTIAL") + f" {args.task}", flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)


if __name__ == "__main__":
    main()
