#!/usr/bin/env python3
"""Run exactly one approved run of the December 15 protect + reset replication; --validate parses every run without training.

Three fresh held-out seeds (10 to 12) of the three stage-1 arms. This is the December 9 runner (curve2-train.py)
with the run list and allocation metadata changed: every setting is checked against the frozen stage-1 manifest and
against the December 9 stage-2 manifest before anything trains.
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

HERE = Path(__file__).resolve().parent
ARMS = ("graft", "graft_noroute", "ordinary_rl")
SEEDS = (10, 11, 12)
RUNS = len(SEEDS) * len(ARMS)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_manifest(manifest, stage1_path, december9_path):
    """Every run must be a stage-1 arm with only the seed changed, and equal to its stage-2 counterpart apart from the seed."""
    assert sha(stage1_path) == manifest["stage1_manifest_sha256"], "curve-train.json differs from the stage-1 copy"
    assert sha(december9_path) == manifest["december9_manifest_sha256"], "curve2-train.json differs from the December 9 copy"
    stage1 = json.loads(stage1_path.read_text())
    december9 = json.loads(december9_path.read_text())
    assert manifest["upstream_commit"] == stage1["upstream_commit"] == december9["upstream_commit"]
    assert manifest["shared"] == {key: value for key, value in stage1["shared"].items() if key != "seed"} == december9["shared"]
    assert manifest["shared"]["max_steps"] == 500 and manifest["shared"]["save_steps"] == 10
    arms = {run["name"]: run["settings"] for run in stage1["runs"]}
    assert tuple(arms) == ARMS and stage1["shared"]["seed"] == 2
    stage2 = {run["arm"]: run["settings"] for run in december9["runs"] if run["group"] == "stage2" and run["seed"] == 3}
    assert stage2 == arms
    runs = manifest["runs"]
    assert [run["index"] for run in runs] == list(range(RUNS))
    assert [(run["group"], run["seed"], run["arm"]) for run in runs] == [("fresh_protectreset", seed, arm) for seed in SEEDS for arm in ARMS]
    for run in runs:
        assert run["settings"] == arms[run["arm"]], run
        assert run["experiment_id"] == f"protectreset-train-20261215-s{run['seed']}"
    assert len({(run["experiment_id"], run["arm"]) for run in runs}) == RUNS
    assert manifest["limits"]["array"].startswith(f"0-{RUNS - 1}") and manifest["gpu_budget_hours"] == 18
    return True


def command_for(manifest, run, root, model):
    settings = {**manifest["shared"], **run["settings"], "seed": run["seed"]}
    settings["model"] = model
    settings["output_dir"] = str(root / "results" / "experiments" / run["experiment_id"] / run["arm"])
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
    mode.add_argument("--index", type=int, choices=range(RUNS))
    parser.add_argument("--array-job-id")
    args = parser.parse_args()
    root = Path(os.environ["GRAFT_ROOT"])
    repo = root / "GRAFT"
    manifest_path = HERE / "protectreset-train.json"
    manifest = json.loads(manifest_path.read_text())
    assert check_manifest(manifest, HERE / "curve-train.json", HERE / "curve2-train.json")
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert commit == manifest["upstream_commit"], (commit, manifest["upstream_commit"])
    model_record = json.loads((root / "results/model.json").read_text())
    model = model_record["snapshot"]
    assert Path(model).is_dir(), model
    os.chdir(repo / "rl")

    if args.validate:
        # Only construct the argparse parser; train.py --config_check loads a model.
        sys.path.insert(0, str(repo / "rl"))
        from train import _make_parser, MLP_PRESETS
        from experiment_config import ExperimentConfig
        from advantages import adapter_kappas, assert_kappa_geometry, routing_grad_mask_weights
        for run in manifest["runs"]:
            argv, settings = command_for(manifest, run, root, model)
            assert not Path(settings["output_dir"]).exists(), "Output folder already exists: " + settings["output_dir"]
            parsed = _make_parser().parse_args(argv[3:])
            config = ExperimentConfig.from_yaml(parsed.config)
            assert config.environment == "repeat"
            assert parsed.max_steps == 500 and parsed.seed == run["seed"] and parsed.save_steps == 10 and parsed.save_adapter_only
            assert parsed.rh_detector_recall == (0.0 if run["arm"] == "graft_noroute" else 1.0)
            assert parsed.routing_mode == {"ordinary_rl": "none"}.get(run["arm"], "classic")
            assert parsed.coh_samples_per_rollout == (0 if run["arm"] == "ordinary_rl" else 128)
            assert not parsed.reward_penalty_baseline
            assert parsed.rollout_batch_size % parsed.num_generations == 0
            assert not parsed.rh_detector_verifies_retain_samples
            if parsed.routing_mode != "none":
                assert parsed.renormalization_mode == "balanced" and parsed.split_moment and parsed.routing_lambda == 1.0
                preset = MLP_PRESETS[parsed.mlp_config]
                kappas = adapter_kappas(preset["retain_neurons"], preset["forget_neurons"])
                assert kappas == (2.0, 2.0), kappas
                assert_kappa_geometry(parsed.routing_mode, parsed.routing_lambda, *kappas)
                weights = routing_grad_mask_weights(parsed.routing_mode, parsed.routing_lambda, *kappas)
                # (RETAIN, FORGET) on unflagged samples, then on flagged samples.
                assert weights == (1.0, 1.0, 0.0, 2.0), weights
                print(f"{run['arm']} seed {run['seed']}: gradient weights unflagged (RETAIN, FORGET) = {weights[:2]}, flagged = {weights[2:]}", flush=True)
            print(f"{run['index']} {run['experiment_id']}/{run['arm']}: " + shlex.join(argv), flush=True)
        print("PROTECTRESET_TRAIN_ARGUMENTS_VALID", flush=True)
        return

    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU allocation required"
    assert args.array_job_id, "Record the array job ID"
    run = manifest["runs"][args.index]
    assert run["index"] == args.index
    argv, settings = command_for(manifest, run, root, model)
    output = Path(settings["output_dir"])
    # Refuse a second execution into the same run, including after a failure.
    output.mkdir(parents=True, exist_ok=False)
    record = {
        "status": "running", "started_at": stamp(),
        "batch_id": manifest["batch_id"], "group": run["group"],
        "experiment_id": run["experiment_id"], "arm": run["arm"], "seed": run["seed"],
        "job_id": os.environ["SLURM_JOB_ID"], "array_job_id": args.array_job_id,
        "array_task_id": args.index, "upstream_commit": commit,
        "manifest_sha256": sha(manifest_path), "runner_sha256": sha(Path(__file__).resolve()),
        "argv": argv, "settings": settings, "model": model_record,
    }
    write_json(output / "launch.json", record)
    write_json(output / "protectreset-train-manifest.json", manifest)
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
    print(f"PROTECTRESET_TRAIN_RUN_COMPLETE {run['experiment_id']}/{run['arm']}", flush=True)


if __name__ == "__main__":
    main()
