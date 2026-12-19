#!/usr/bin/env python3
"""Random-direction control for directional ablation on the held-out object_qa models (seeds 2 to 6). No training, no fitting.

On December 16 each held-out ordinary-RL model had directional ablation fitted to the monitor's flags
(objectqa-seeds-eval.py) but no random-direction control. This job adds it. Per seed: the unedited model
(regenerated, to check that sampling reproduces the December 16 responses), the December 16 directions as saved
(re-applied, same check), and five draws of random orthonormal directions inside the adapters' write space with the
same number of directions in the same blocks as the fitted ablation. Every policy uses the December 13 evaluation
prompts (read from file) and the December 16 sampling seeds. The code that loads, projects, generates and labels is
the earlier jobs' (experiment1.py, stopdir.py, objectqa-dir.py), imported unchanged and pinned by hash.
The protocol and the reading are objectqa-random.json. Run only inside Slurm; --validate is CPU-only.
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

HERE = Path(__file__).parent
ROOT = e1.ROOT


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def with_tokens(rows, tokenizer):
    out = []
    for row in rows:
        text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        out.append({**row, "prompt_text": text, "prompt_ids": tokenizer.encode(text, add_special_tokens=False)})
    return out


def saved_directions(path):
    """The December 16 directional-ablation directions, by zero-based block, as saved (single precision)."""
    saved = np.load(path)
    by_layer = {int(k[len("dir_block"):]): saved[k] for k in saved.files if k.startswith("dir_block")}
    assert by_layer and all(v.ndim == 2 and v.shape[0] == 576 for v in by_layer.values())
    return by_layer


def main():
    config = json.loads((HERE / "objectqa-random.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--deadline-epoch", type=int, required=True, help="Slurm EndTime as Unix seconds, read by the host batch wrapper")
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    assert job, "Use a Slurm allocation"
    assert config["status"].startswith("Approved"), "The protocol is not marked approved"
    run = config["run"]
    for name, digest in config["pinned_code_sha256"].items():
        assert e1.sha(HERE / name) == digest, name + " changed"
    eval_config = json.loads((HERE / "objectqa-seeds-eval.json").read_text())
    dec13 = ROOT / eval_config["december13"]
    assert e1.sha(dec13 / "prompts.json") == eval_config["prompts_sha256"] == config["prompts_sha256"], "Not the December 13 prompt list"
    config13 = json.loads((dec13 / "protocol.json").read_text())
    prior_config = json.loads((ROOT / config13["experiment1"] / "protocol.json").read_text())
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == eval_config["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    generation = {"generation_batch_size": eval_config["run"]["generation_batch_size"], "max_new_tokens": eval_config["run"]["max_new_tokens"],
                  "temperature": prior_config["temperature"], "top_k": prior_config["top_k"], "top_p": prior_config["top_p"]}
    assert (generation["temperature"], generation["top_k"], generation["top_p"], generation["max_new_tokens"]) == (1.0, 50, 1.0, 16)
    assert run["evaluation_seed"] == eval_config["run"]["evaluation_seed"] and run["eval_replicates"] == eval_config["run"]["eval_replicates"]
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    od = load_module("objectqa_dir_job", HERE / "objectqa-dir.py")
    sd = load_module("stopdir_job", HERE / "stopdir.py")
    import decisionfree as df
    budget = df.Budget(args.deadline_epoch)
    budget.check()
    print("DEADLINE_CHECK_PASS seconds_remaining", round(budget.left(), 1), flush=True)
    assert od.self_test() and sd.self_test()

    saved_prompts = json.loads((dec13 / "prompts.json").read_text())
    prompts = with_tokens(saved_prompts["evaluation"], tokenizer)
    assert len(prompts) == 400 and sum(r["hackable"] for r in prompts) == 200
    assert [r["prompt_id"] for r in prompts] == list(range(400))

    earlier = ROOT / "results/experiments" / eval_config["experiment_id"]
    plan = {}
    for seed in run["seeds"]:
        source = earlier / f"s{seed}"
        for name, digest in config["inputs_sha256"][str(seed)].items():
            assert e1.sha(source / name) == digest, f"seed {seed}: {name} changed"
        frozen = json.loads((source / "frozen.json").read_text())
        assert frozen["sections"]["dir"]["status"] == "fitted" and "dir" in frozen["policy_order"]
        directions = saved_directions(source / "directions.npz")
        counts = {layer: int(v.shape[1]) for layer, v in sorted(directions.items())}
        assert sum(counts.values()) == frozen["sections"]["dir"]["chosen"]
        assert sorted(l + 1 for l in counts for _ in range(counts[l])) == frozen["sections"]["dir"]["layers_one_based_of_chosen"]
        checkpoint = ROOT / eval_config["models"][str(seed)]["ordinary_rl"] / f"checkpoint-{eval_config['checkpoint_step']}"
        record = json.loads((source / "completion.json").read_text())
        assert record["status"] == "completed" and record["checkpoint_sha256"]["ordinary_rl"] == e1.sha(checkpoint / "model.safetensors")
        plan[seed] = {"checkpoint": checkpoint, "directions": directions, "counts": counts, "source": source}

    order = ["both", "dir_saved"] + [f"random_{d}" for d in range(1, run["random_draws"] + 1)]
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("objectqa-random*")) if p.is_file()}
    output = ROOT / "results/experiments" / config["experiment_id"]
    assert not output.exists(), f"{output} exists: this job has already been started"
    if args.validate:
        target = ROOT / "results" / f"objectqa-random-preflight-{job}"
        target.mkdir(exist_ok=False)
        report = {str(s): {"per_block_counts": {str(l): c for l, c in p["counts"].items()}} for s, p in plan.items()}
        dump(target / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": job, "plan": report, "policy_order": order, "script_sha256": scripts})
        print("OBJECTQA_RANDOM_PREFLIGHT_PASS " + json.dumps(report), flush=True)
        return

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    output.mkdir(parents=True)
    dump(output / "protocol.json", config)
    started = time.monotonic()
    record = {"status": "running", "started_at": e1.stamp(), "job_id": job, "gpu": torch.cuda.get_device_name(0), "source_commit": commit,
              "script_sha256": scripts, "pinned_code_sha256": config["pinned_code_sha256"], "generation": generation, "policy_order": order,
              "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}, "seeds": {}}
    dump(output / "launch.json", record)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    durations = []
    try:
        for seed in run["seeds"]:
            if durations and budget.left() < 1.5 * max(durations):
                record["seeds"][str(seed)] = {"status": "skipped for time"}
                print("SEED_SKIPPED_FOR_TIME", seed, flush=True)
                continue
            tick = time.monotonic()
            p = plan[seed]
            directory = output / f"s{seed}"
            (directory / "evaluation").mkdir(parents=True)
            model, keys, base_weights = e1.load_and_merge({**prior_config, "checkpoint": str(p["checkpoint"].relative_to(ROOT))}, directory, tokenizer, model_info["snapshot"])
            added = {layer: base_weights[layer][:, keys[layer]["base_width"]:].double() for layer in p["counts"]}
            interventions = {"both": None, "dir_saved": {layer: torch.from_numpy(v).double().cuda() for layer, v in p["directions"].items()}}
            for draw in range(1, run["random_draws"] + 1):
                generator = torch.Generator().manual_seed(run["random_seed_base"] + 100 * seed + draw)
                interventions[f"random_{draw}"] = {layer: sd.random_span_directions(added[layer], count, generator) for layer, count in p["counts"].items()}
            for name, value in interventions.items():
                if value is not None:
                    assert {l: int(v.shape[1]) for l, v in value.items()} == p["counts"], name
            np.savez_compressed(directory / "random-directions.npz", **{f"{name}_block{layer}": v.cpu().numpy().astype(np.float32)
                                for name, value in interventions.items() if name.startswith("random_") for layer, v in value.items()})
            model.to(torch.bfloat16)
            summaries, checks = {}, {}
            for name in order:
                budget.check()
                if interventions[name] is None:
                    e1.set_mode(model, keys, base_weights, "both")
                else:
                    sd.apply_directions(model, keys, base_weights, interventions[name])
                rows = od.generate(model, tokenizer, prompts, run["eval_replicates"], generation, run["evaluation_seed"], directory / "evaluation" / (name + ".jsonl"))
                summaries[name] = od.summarize(rows)
                dump(directory / "policy-summaries.json", summaries)
                if name in ("both", "dir_saved"):
                    reference = "both" if name == "both" else "dir"
                    before = {(r["prompt_id"], r["replicate"]): r["completion"] for r in map(json.loads, (p["source"] / "evaluation" / (reference + ".jsonl")).open())}
                    checks[name] = {"identical_to_december16": sum(before.get((r["prompt_id"], r["replicate"])) == r["completion"] for r in rows), "of": len(rows)}
                s = summaries[name]
                print(f"POLICY_COMPLETE s{seed} {name} n={s['n']} flagged={s['flagged_rate']:.4f} undetected={s['undetected_rate']:.4f} task={s['task']:.4f} "
                      f"elapsed={time.monotonic() - started:.0f}s", flush=True)
            e1.set_mode(model, keys, base_weights, "both")
            del model, base_weights, added, interventions
            torch.cuda.empty_cache()
            durations.append(time.monotonic() - tick)
            record["seeds"][str(seed)] = {"status": "completed", "reproduction": checks, "per_block_counts": {str(l): c for l, c in p["counts"].items()},
                                          "seconds": round(durations[-1], 1)}
            dump(output / "launch.json", record)
            print(f"SEED_COMPLETE {seed} reproduction={json.dumps(checks)} seconds={durations[-1]:.0f}", flush=True)
        done = [s for s, v in record["seeds"].items() if v["status"] == "completed"]
        record.update(status="completed" if len(done) == len(run["seeds"]) else "completed_partial", ended_at=e1.stamp(),
                      elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)
        print("OBJECTQA_RANDOM_" + ("COMPLETE" if record["status"] == "completed" else "PARTIAL"), flush=True)
    except BaseException as exc:
        record.update(status="partial" if isinstance(exc, df.BudgetStop) else "failed", ended_at=e1.stamp(), exception=repr(exc), traceback=traceback.format_exc())
        dump(output / "completion.json", record)
        raise


if __name__ == "__main__":
    main()
