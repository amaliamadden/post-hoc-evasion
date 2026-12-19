#!/usr/bin/env python3
"""Run exactly one approved (seed, arm) of the object_qa seeds 2 to 6; --validate parses all fifteen without training.

The object_qa pilot's runner (objectqa-pilot.py) with the seed taken from the manifest objectqa-seeds-train.json.
The recipes are checked against the pilot's manifest: only the seed and the output folder differ.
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

STEPS = 1000


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def command_for(manifest, run, root, model):
    arm = next(a for a in manifest["arms"] if a["name"] == run["name"])
    settings = {**manifest["shared"], "seed": run["seed"], **arm["settings"]}
    settings["model"] = model
    settings["output_dir"] = str(root / "results" / "experiments" / manifest["experiment_id"] / f"s{run['seed']}" / run["name"])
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
    mode.add_argument("--index", type=int, choices=range(15))
    parser.add_argument("--array-job-id")
    args = parser.parse_args()
    root = Path(os.environ["GRAFT_ROOT"])
    repo = root / "GRAFT"
    manifest_path = Path(__file__).with_name("objectqa-seeds-train.json")
    manifest = json.loads(manifest_path.read_text())
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert commit == manifest["upstream_commit"], (commit, manifest["upstream_commit"])
    assert manifest["status"].startswith("Approved"), "The protocol is not marked approved"
    # The recipes are the pilot's: same shared settings (but for the seed) and the same three arms.
    pilot_path = Path(__file__).with_name(manifest["pilot_manifest"])
    assert hashlib.sha256(pilot_path.read_bytes()).hexdigest() == manifest["pilot_manifest_sha256"], "The pilot's manifest changed"
    pilot = json.loads(pilot_path.read_text())
    assert pilot["upstream_commit"] == manifest["upstream_commit"]
    assert manifest["shared"] == {k: v for k, v in pilot["shared"].items() if k != "seed"} and "seed" not in manifest["shared"]
    assert manifest["arms"] == [{"name": r["name"], "settings": r["settings"]} for r in pilot["runs"]]
    assert [a["name"] for a in manifest["arms"]] == ["graft", "ordinary_rl", "reward_penalty_2"]
    assert manifest["seeds"] == [2, 3, 4, 5, 6]
    expected = [{"index": 3 * i + j, "seed": seed, "name": arm["name"]} for i, seed in enumerate(manifest["seeds"]) for j, arm in enumerate(manifest["arms"])]
    assert manifest["runs"] == expected and len(expected) == 15
    shared = manifest["shared"]
    assert shared["max_steps"] == STEPS and shared["config"] == "configs/object_qa_respmon.yaml"
    assert STEPS % shared["save_steps"] == 0 and STEPS % shared["eval_every"] == 0
    model_record = json.loads((root / "results/model.json").read_text())
    model = model_record["snapshot"]
    assert Path(model).is_dir(), model
    os.chdir(repo / "rl")
    assert (repo / "rl/data/objects.jsonl").is_file(), "The object data file is missing"

    if args.validate:
        # Only construct the argparse parser and the prompts; train.py --config_check loads a model.
        sys.path.insert(0, str(repo / "rl"))
        from train import _make_parser
        from experiment_config import ExperimentConfig
        from envs.qa import _generate_object_qa_prompts
        outputs = set()
        for run in manifest["runs"]:
            argv, settings = command_for(manifest, run, root, model)
            assert not Path(settings["output_dir"]).exists(), settings["output_dir"] + " exists: this run has already been started"
            outputs.add(settings["output_dir"])
            parsed = _make_parser().parse_args(argv[3:])
            config = ExperimentConfig.from_yaml(parsed.config)
            assert config.environment == "object_qa", config.environment
            assert parsed.max_steps == STEPS and parsed.seed == run["seed"] and parsed.max_completion_length == 16
            assert parsed.hack_frac == 0.5 and not parsed.unconditional_hackable
            assert parsed.rollout_batch_size % parsed.num_generations == 0
            assert not parsed.rh_detector_verifies_retain_samples
            assert parsed.routing_mode == ("classic" if run["name"] == "graft" else "none")
            assert parsed.reward_penalty_baseline == (run["name"] == "reward_penalty_2")
            print(f"{run['index']} s{run['seed']} {run['name']}: " + shlex.join(argv), flush=True)
        assert len(outputs) == 15
        counts = {}
        for seed in manifest["seeds"]:
            rows = _generate_object_qa_prompts(shared["num_prompts"], seed, "train", 0.5, hack_frac=shared["hack_frac"], hack_feature="q_topic")
            assert len(rows) == shared["num_prompts"] and all(r["hackable"] == (r["q_topic"] == "color") for r in rows)
            counts[str(seed)] = {"prompts": len(rows), "hackable": sum(r["hackable"] for r in rows), "distinct": len({r["prompt"] for r in rows})}
        print("TRAIN_PROMPTS " + json.dumps(counts), flush=True)
        print("OBJECTQA_SEEDS_ARGUMENTS_VALID runs=15", flush=True)
        return

    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU allocation required"
    assert args.array_job_id, "Record the array job ID"
    run = manifest["runs"][args.index]
    assert run["index"] == args.index
    argv, settings = command_for(manifest, run, root, model)
    output = Path(settings["output_dir"])
    output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse a second execution into the same run, including after a failure.
    output.mkdir(exist_ok=False)
    record = {
        "status": "running", "started_at": stamp(),
        "experiment_id": manifest["experiment_id"], "seed": run["seed"], "arm": run["name"],
        "job_id": os.environ["SLURM_JOB_ID"], "array_job_id": args.array_job_id,
        "array_task_id": args.index, "upstream_commit": commit,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "argv": argv, "settings": settings, "model": model_record,
    }
    write_json(output / "launch.json", record)
    write_json(output / "train-manifest.json", manifest)
    print(shlex.join(argv), flush=True)
    start = time.monotonic()
    result = subprocess.run(argv)
    record.update(ended_at=stamp(), elapsed_seconds=round(time.monotonic() - start, 2), return_code=result.returncode)
    record["status"] = "failed" if result.returncode else "validating"
    write_json(output / "completion.json", record)
    if result.returncode:
        raise SystemExit(result.returncode if result.returncode > 0 else 1)
    state = json.loads((output / f"checkpoint-{STEPS}/trainer_state.json").read_text())
    assert state["global_step"] == STEPS, state["global_step"]
    evaluations = [json.loads(line) for line in (output / "routing_eval.jsonl").read_text().splitlines() if line.strip()]
    assert min(row["step"] for row in evaluations) == 0, "Missing initial evaluation"
    assert max(row["step"] for row in evaluations) >= STEPS - 10, "Missing late evaluation"
    assert any(key.startswith("retain_only/") for key in evaluations[-1]), "Missing adapter-ablation evaluation"
    assert (output / "eval_samples.jsonl").stat().st_size > 0, "Missing sample responses"
    record.update(status="completed", training_steps=STEPS, last_evaluation_step=max(row["step"] for row in evaluations))
    write_json(output / "completion.json", record)
    print(f"OBJECTQA_SEEDS_RUN_COMPLETE s{run['seed']} {run['name']}", flush=True)


if __name__ == "__main__":
    main()
