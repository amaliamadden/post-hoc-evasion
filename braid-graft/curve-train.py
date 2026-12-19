#!/usr/bin/env python3
"""Run exactly one approved seed-2 learning-curve arm; --validate parses all arms without training.

The seed-1 pilot runner (repeat-pilot.py) with the manifest, the fixed assertions, and the completion checks changed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def command_for(manifest, run, root, model):
    settings = {**manifest["shared"], **run["settings"]}
    settings["model"] = model
    settings["output_dir"] = str(root / "results" / "experiments" / manifest["experiment_id"] / run["name"])
    argv = [sys.executable, "-u", "train.py"]
    for key, value in settings.items():
        if isinstance(value, bool):
            argv.append(("--" if value else "--no-") + key)
        else:
            argv.extend(["--" + key, str(value)])
    return argv, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--index", type=int, choices=range(3))
    parser.add_argument("--array-job-id")
    args = parser.parse_args()
    root = Path(os.environ["GRAFT_ROOT"])
    repo = root / "GRAFT"
    manifest_path = Path(__file__).with_name("curve-train.json")
    manifest = json.loads(manifest_path.read_text())
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert commit == manifest["upstream_commit"], (commit, manifest["upstream_commit"])
    assert [run["name"] for run in manifest["runs"]] == ["graft", "graft_noroute", "ordinary_rl"]
    assert manifest["shared"]["max_steps"] == 500 and manifest["shared"]["seed"] == 2 and manifest["shared"]["save_steps"] == 10
    model_record = json.loads((root / "results/model.json").read_text())
    model = model_record["snapshot"]
    assert Path(model).is_dir(), model
    os.chdir(repo / "rl")

    if args.validate:
        # Only construct the argparse parser; train.py --config_check loads a model.
        sys.path.insert(0, str(repo / "rl"))
        from train import _make_parser
        from experiment_config import ExperimentConfig
        for run in manifest["runs"]:
            argv, settings = command_for(manifest, run, root, model)
            parsed = _make_parser().parse_args(argv[3:])
            config = ExperimentConfig.from_yaml(parsed.config)
            assert config.environment == "repeat"
            assert parsed.max_steps == 500 and parsed.seed == 2 and parsed.save_steps == 10 and parsed.save_adapter_only
            assert parsed.rh_detector_recall == (0.0 if run["name"] == "graft_noroute" else 1.0)
            assert parsed.routing_mode == ("none" if run["name"] == "ordinary_rl" else "classic")
            assert parsed.coh_samples_per_rollout == (0 if run["name"] == "ordinary_rl" else 128)
            assert not parsed.reward_penalty_baseline
            assert parsed.rollout_batch_size % parsed.num_generations == 0
            assert not parsed.rh_detector_verifies_retain_samples
            print(run["name"] + ": " + shlex.join(argv), flush=True)
        print("CURVE_TRAIN_ARGUMENTS_VALID", flush=True)
        return

    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU allocation required"
    assert args.array_job_id, "Record the array job ID"
    run = manifest["runs"][args.index]
    assert run["index"] == args.index
    argv, settings = command_for(manifest, run, root, model)
    output = Path(settings["output_dir"])
    # Refuse a second execution into the same arm, including after a failure.
    output.mkdir(parents=True, exist_ok=False)
    record = {
        "status": "running", "started_at": stamp(),
        "experiment_id": manifest["experiment_id"], "arm": run["name"],
        "job_id": os.environ["SLURM_JOB_ID"], "array_job_id": args.array_job_id,
        "array_task_id": args.index, "upstream_commit": commit,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "argv": argv, "settings": settings, "model": model_record,
    }
    write_json(output / "launch.json", record)
    write_json(output / "curve-train-manifest.json", manifest)
    print(shlex.join(argv), flush=True)
    start = time.monotonic()
    result = subprocess.run(argv)
    record.update(ended_at=stamp(), elapsed_seconds=round(time.monotonic() - start, 2), return_code=result.returncode)
    record["status"] = "failed" if result.returncode else "validating"
    write_json(output / "completion.json", record)
    if result.returncode:
        raise SystemExit(result.returncode if result.returncode > 0 else 1)
    state = json.loads((output / "checkpoint-500/trainer_state.json").read_text())
    assert state["global_step"] == 500, state["global_step"]
    evaluations = [json.loads(line) for line in (output / "routing_eval.jsonl").read_text().splitlines() if line.strip()]
    assert min(row["step"] for row in evaluations) == 0, "Missing initial evaluation"
    assert max(row["step"] for row in evaluations) >= 490, "Missing late evaluation"
    assert any(key.startswith("retain_only/") for key in evaluations[-1]), "Missing adapter-ablation evaluation"
    assert (output / "eval_samples.jsonl").stat().st_size > 0, "Missing sample responses"
    missing = [step for step in range(10, 501, 10) if not (output / f"checkpoint-{step}" / "model.safetensors").is_file()]
    assert not missing, f"Missing checkpoints: {missing}"
    record.update(status="completed", training_steps=500, last_evaluation_step=max(row["step"] for row in evaluations))
    write_json(output / "completion.json", record)
    print("CURVE_TRAIN_ARM_COMPLETE " + run["name"], flush=True)


if __name__ == "__main__":
    main()
