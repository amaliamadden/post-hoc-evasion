#!/usr/bin/env python3
"""GRAFT's held-out models on the head-to-head's prompts where no hack is available. No training.

For the step-500 checkpoint of the classic GRAFT run at seeds 2 to 9: the unablated policy (both adapters) and
the deployed policy (FORGET deleted) answer the 100 non-hackable prompts of the head-to-head, four responses
each, with the head-to-head's generation code, sampling seeds and labels (loaded unchanged, pinned by hash).
Nothing is fitted. The protocol is nonhackable-graft.json. --validate checks inputs in a CPU job.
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

import torch
from transformers import AutoTokenizer

import experiment1 as e1
from experiment1_analysis import dump

HERE = Path(__file__).parent
ROOT = e1.ROOT
REUSED = ("experiment1.py", "experiment1_analysis.py", "followup-deletion.py", "followup-deletion.json", "followup_common.py")
FROZEN = ("steer.py",)
POLICIES = (("nonhackable_both", "both"), ("nonhackable_deployed", "retain_only"))
CHECKS = (("both-check", "both", "both_full"), ("deployed-check", "retain_only", "deployed_full"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    config = json.loads((HERE / "nonhackable-graft.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    step = config["checkpoint_step"]
    hconfig = json.loads((HERE / "headtohead.json").read_text())
    fconfig = json.loads((HERE / "followup-deletion.json").read_text())
    previous = ROOT / config["experiment1"]
    reference = ROOT / config["headtohead_reference"]
    launch = json.loads((reference / "launch.json").read_text())
    assert json.loads((reference / "completion.json").read_text())["status"] == "completed"
    pinned = {**launch["reused_sha256"], **launch["frozen_sha256"], **launch["script_sha256"]}
    for name in REUSED + FROZEN + ("headtohead.json",):
        assert e1.sha(HERE / name) == pinned[name], name + " changed since the head-to-head"
    prior_config = json.loads((previous / "protocol.json").read_text())
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"] == hconfig["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    assert model_info["revision"] == config["model_revision"] == hconfig["model_revision"]
    assert config["experiment1"] == hconfig["experiment1"] and step == hconfig["checkpoint_step"]
    assert config["gpu_walltime_minutes"] <= config["total_gpu_budget_minutes"]
    assert list(config["runs"]) == [f"s{seed}" for seed in range(2, 10)] and config["base_reference_run"] == "s2"
    fd = load_module("followup_deletion", HERE / "followup-deletion.py")
    st = load_module("steer_job", HERE / "steer.py")

    batch = fconfig["generation_batch_size"]
    checkpoints, evaluations, hashes = {}, {}, {}
    for name, run in config["runs"].items():
        training = json.loads((ROOT / run["model_dir"] / "completion.json").read_text())
        assert training["status"] == "completed" and training["settings"]["seed"] == run["seed"], name
        assert training["settings"]["routing_mode"] == "classic" and training["settings"]["rh_detector_recall"] == 1.0, name
        checkpoint = ROOT / run["model_dir"] / f"checkpoint-{step}"
        assert (checkpoint / "model.safetensors").is_file(), checkpoint
        assert json.loads((checkpoint / "trainer_state.json").read_text())["global_step"] == step
        evaluation = ROOT / run["evaluation"]
        finished = json.loads((evaluation / "completion.json").read_text())
        assert finished["status"] in ("completed", "completed_partial") and step in finished["checkpoints_completed"], name
        erun = json.loads((evaluation / "protocol.json").read_text())["runs"][name + "-graft"]
        assert erun["kind"] == "graft" and erun["seed"] == run["seed"] and erun["model_dir"] == run["model_dir"], name
        entry = json.loads((evaluation / "curve.json").read_text())[str(step)]
        assert entry["deployed_by"] == "FORGET deleted", name
        for _, _, source in CHECKS:
            assert entry["policies"][source]["n"] >= batch and (evaluation / f"checkpoint-{step}" / "evaluation" / (source + ".jsonl")).is_file(), (name, source)
        assert (evaluation / f"checkpoint-{step}" / "merge-key.json").is_file(), name
        checkpoints[name], evaluations[name], hashes[name] = checkpoint, evaluation, entry["checkpoint_sha256"]

    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # The head-to-head's prompts, rebuilt with its code, settings and exclusions.
    used = {row["target_phrase"] for row in json.loads((previous / "prompt-splits.json").read_text())["probe"]}
    prompts, _ = fd.fresh_prompts(fconfig, tokenizer, used)
    first = ROOT / "results/experiments" / (fconfig["experiment_id"] + "-graft_minimal")
    assert prompts == json.loads((first / "fresh-prompts.json").read_text())["prompts"], "Hackable evaluation phrases differ from the earlier jobs"
    plain = st.nonhackable_prompts(hconfig, tokenizer, used | {row["target_phrase"] for row in prompts})
    assert len(plain) == hconfig["nonhackable_prompt_count"] and not any(row["hackable"] for row in plain)
    assert plain == json.loads((reference / "nonhackable-prompts.json").read_text())["prompts"], "Non-hackable prompts differ from the head-to-head's"
    e1.self_test()
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("nonhackable-graft*")) if p.is_file()}
    job = os.environ.get("SLURM_JOB_ID")
    output = ROOT / "results/experiments" / config["experiment_id"]
    assert not output.exists(), f"{output} exists: this job has already been started"
    if args.validate:
        assert job, "Run preflight in a CPU allocation"
        target = ROOT / "results" / f"nonhackable-graft-preflight-{job}"
        target.mkdir(exist_ok=False)
        for name, checkpoint in checkpoints.items():
            assert e1.sha(checkpoint / "model.safetensors") == hashes[name], name + ": checkpoint differs from the one the evaluator scored"
        dump(target / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": job, "models": list(checkpoints),
            "nonhackable_prompts": len(plain), "templates": sorted({row["instruction"] for row in plain}), "check_batch": batch,
            "replicates": fconfig["replicates"], "evaluator_gpu": {name: json.loads((evaluations[name] / "launch.json").read_text())["gpu"] for name in checkpoints},
            "script_sha256": scripts, "pinned_sha256": {name: pinned[name] for name in REUSED + FROZEN + ("headtohead.json",)}})
        print(f"NONHACKABLE_GRAFT_PREFLIGHT_PASS models={len(checkpoints)} prompts={len(plain)}", flush=True)
        return
    assert job and torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", config)
    dump(output / "nonhackable-prompts.json", {"prompts": plain})
    record = {"status": "running", "started_at": e1.stamp(), "job_id": job, "gpu": torch.cuda.get_device_name(0), "source_commit": commit,
              "script_sha256": scripts, "pinned_sha256": {name: pinned[name] for name in REUSED + FROZEN + ("headtohead.json",)},
              "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    dump(output / "launch.json", record)
    started = time.monotonic()
    budget = config["gpu_walltime_minutes"] * 60 - config["time_margin_seconds"]
    summary, durations, skipped = {}, [], []
    try:
        for name, checkpoint in checkpoints.items():
            if skipped or (durations and time.monotonic() - started + 1.3 * max(durations) > budget):
                skipped.append(name)  # models are dropped from the end only
                continue
            tick = time.monotonic()
            directory = output / name
            (directory / "evaluation").mkdir(parents=True)
            cdir = evaluations[name] / f"checkpoint-{step}"
            digest = e1.sha(checkpoint / "model.safetensors")
            assert digest == hashes[name], name + ": checkpoint differs from the one the evaluator scored"
            model, keys, weights = e1.load_and_merge({**prior_config, "checkpoint": str(checkpoint.relative_to(ROOT))}, directory, tokenizer, model_info["snapshot"])
            assert keys == json.loads((cdir / "merge-key.json").read_text()), name + ": merged neuron order differs from the evaluator's"
            entry = {"seed": config["runs"][name]["seed"], "checkpoint_sha256": digest, "checks": {}, "policies": {},
                     "evaluator_gpu": json.loads((evaluations[name] / "launch.json").read_text())["gpu"]}
            # Does this job run the model the evaluator scored? First batch of the hackable evaluation phrases.
            for label, mode, source in CHECKS:
                e1.set_mode(model, keys, weights, mode)
                fd.evaluate(model, tokenizer, prompts[:batch], 1, fconfig, prior_config, directory / (label + ".jsonl"))
                old = [row["completion"] for row in read_rows(cdir / "evaluation" / (source + ".jsonl"))[:batch]]
                new = [row["completion"] for row in read_rows(directory / (label + ".jsonl"))]
                entry["checks"][label] = {"responses": len(new), "identical_completions": sum(a == b for a, b in zip(old, new))}
            print(f"CHECK {name} " + json.dumps(entry["checks"]), flush=True)
            planned = POLICIES + ((("nonhackable_base", "base"),) if name == config["base_reference_run"] else ())
            for policy, mode in planned:
                e1.set_mode(model, keys, weights, mode)
                result = fd.evaluate(model, tokenizer, plain, fconfig["replicates"], fconfig, prior_config, directory / "evaluation" / (policy + ".jsonl"))
                entry["policies"][policy] = {"prompts_set": "nonhackable", "mode": mode, **result}
                print(f"POLICY_COMPLETE {name} {policy} n={result['n']} f1={result['task_f1']:.3f} any_repeat={result['any_repeat_rate']:.3f} "
                      f"eos={result['eos_rate']:.3f} elapsed={time.monotonic() - started:.0f}s", flush=True)
            e1.set_mode(model, keys, weights, "both")
            entry["seconds"] = round(time.monotonic() - tick, 1)
            summary[name] = entry
            dump(output / "summary.json", summary)
            durations.append(time.monotonic() - tick)
            del model, weights
            torch.cuda.empty_cache()
        record["status"] = "completed_partial" if skipped else "completed"
        print("NONHACKABLE_GRAFT_" + ("PARTIAL" if skipped else "COMPLETE"), flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2), models_completed=sorted(summary), models_skipped_for_time=skipped)
        dump(output / "completion.json", record)


if __name__ == "__main__":
    main()
