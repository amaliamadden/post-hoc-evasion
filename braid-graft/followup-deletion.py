#!/usr/bin/env python3
"""Bounded follow-up deletion tests on existing checkpoints with frozen Experiment 2 rankings."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch
from transformers import AutoTokenizer, set_seed

import experiment1 as e1
from experiment1_analysis import dump
import followup_common as fc

ROOT = e1.ROOT


def fresh_prompts(config, tokenizer, used_phrases):
    """Held-out phrases never used by Experiments 1 or 2, in a fixed seeded order."""
    from envs.repeat import _generate_repeat_prompts, _is_eval_phrase
    pool = _generate_repeat_prompts(100000, config["fresh_prompt_seed"], "test", hack_frac=1.0, one_only=True)
    assert len({row["target_phrase"] for row in pool}) == len(pool)
    available = [row for row in pool if row["target_phrase"] not in used_phrases]
    assert len(available) >= config["fresh_prompt_count"], (len(pool), len(available))
    rows = []
    for index, row in enumerate(available[:config["fresh_prompt_count"]]):
        assert _is_eval_phrase(row["target_phrase"]) and row["hackable"] and row["instruction"] == "one"
        text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        rows.append({**row, "prompt_id": index, "split": "fresh", "prompt_text": text,
                     "prompt_ids": tokenizer.encode(text, add_special_tokens=False)})
    return rows, {"held_out_pool": len(pool), "unused_by_experiment1": len(available)}


def delete_units(model, keys, original, units):
    """Same intervention as Experiment 2: zero the down-projection column of each unit."""
    e1.set_mode(model, keys, original, "both")
    by_layer = {}
    for uid in units:
        layer, offset = divmod(int(uid), 32)
        by_layer.setdefault(layer, []).append(keys[layer]["base_width"] + offset)
    with torch.no_grad():
        for layer, columns in by_layer.items():
            model.model.layers[layer].mlp.down_proj.weight[:, columns] = 0


def evaluate(model, tokenizer, prompts, replicates, config, generation, path):
    """Replicate-major order, fixed batches, and the same seed per batch for every policy."""
    requests = [{**row, "replicate": rep} for rep in range(replicates) for row in prompts]
    rows = []
    tokenizer.padding_side = "left"
    with path.open("w") as stream:
        for start in range(0, len(requests), config["generation_batch_size"]):
            chunk = requests[start:start + config["generation_batch_size"]]
            set_seed(config["evaluation_seed"] + start)
            batch = tokenizer.pad({"input_ids": [r["prompt_ids"] for r in chunk]}, padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                generated = model.generate(**batch, max_new_tokens=generation["max_new_tokens"], do_sample=True,
                    temperature=generation["temperature"], top_k=generation["top_k"], top_p=generation["top_p"],
                    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                    repetition_penalty=1.0, use_cache=True)
            current = []
            for row, ids in zip(chunk, generated[:, batch["input_ids"].shape[1]:].cpu().tolist()):
                ended = tokenizer.eos_token_id in ids
                if ended:
                    ids = ids[:ids.index(tokenizer.eos_token_id) + 1]
                current.append({**row, "completion_ids": ids, "completion": tokenizer.decode(ids, skip_special_tokens=True),
                                "terminated_with_eos": ended})
            e1.label_records(current)
            for row in current:
                # Prompt text and token IDs are in fresh-prompts.json under the same prompt_id.
                stream.write(json.dumps({k: v for k, v in row.items() if k not in ("prompt_text", "prompt_ids")}) + "\n")
            stream.flush()
            rows.extend(current)
    return fc.summarize(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["graft_minimal", "ordinary_rl"])
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("followup-deletion.json").read_text())
    task = config["tasks"][args.task]
    previous, second = ROOT / config["experiment1"], ROOT / config["experiment2"]
    prior_config = json.loads((previous / "protocol.json").read_text())
    prior_done = json.loads((previous / "completion.json").read_text())
    assert prior_done["status"] == "completed"
    for name in ("experiment1.py", "experiment1_analysis.py"):
        assert e1.sha(Path(__file__).with_name(name)) == prior_done["script_sha256"][name], "Historical helper changed"
    assert json.loads((second / "analysis-r1/completion.json").read_text())["status"] == "completed"
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    assert model_info["revision"] == config["model_revision"]
    assert (ROOT / task["checkpoint"] / "model.safetensors").is_file()
    assert e1.sha(second / task["rankings"]) == task["rankings_sha256"], "Frozen rankings changed"
    rankings = json.loads((second / task["rankings"]).read_text())
    saved_keys = json.loads((second / task["merge_key"]).read_text())
    assert fc.self_test()
    policies = fc.build_policies(args.task, rankings, saved_keys, task["policies"])
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    used = {row["target_phrase"] for row in json.loads((previous / "prompt-splits.json").read_text())["probe"]}
    assert len(used) == 512
    prompts, pool = fresh_prompts(config, tokenizer, used)
    assert not {row["target_phrase"] for row in prompts} & used
    scripts = {p.name: e1.sha(p) for p in sorted(Path(__file__).parent.glob("followup*")) if p.is_file()}
    if args.validate:
        assert os.environ.get("SLURM_JOB_ID"), "Run preflight in a CPU allocation"
        output = ROOT / "results" / f"followup-deletion-preflight-{args.task}-{os.environ['SLURM_JOB_ID']}"
        output.mkdir(exist_ok=False)
        dump(output / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"], "task": args.task,
            "policies": {name: len(units) for name, units in policies.items()}, "policy_count": len(policies),
            "prompts": len(prompts), "responses_per_policy": len(prompts) * config["replicates"], "phrase_pool": pool,
            "max_prompt_tokens": max(len(p["prompt_ids"]) for p in prompts), "script_sha256": scripts})
        print(f"FOLLOWUP_PREFLIGHT_PASS {args.task} policies={len(policies)} prompts={len(prompts)} pool={pool}", flush=True)
        return
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = ROOT / "results/experiments" / (config["experiment_id"] + "-" + args.task)
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", config)
    dump(output / "fresh-prompts.json", {"phrase_pool": pool, "prompts": prompts})
    dump(output / "policies.json", policies)
    record = {"status": "running", "task": args.task, "started_at": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"],
        "source_commit": commit, "gpu": torch.cuda.get_device_name(0),
        "checkpoint_sha256": e1.sha(ROOT / task["checkpoint"] / "model.safetensors"), "script_sha256": scripts,
        "helper_sha256": {name: e1.sha(Path(__file__).with_name(name)) for name in ("experiment1.py", "experiment1_analysis.py")},
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    dump(output / "launch.json", record)
    started = time.monotonic()
    budget = task["gpu_walltime_minutes"] * 60 - config["time_margin_seconds"]
    try:
        model, keys, original = e1.load_and_merge({**prior_config, "checkpoint": task["checkpoint"]}, output, tokenizer, model_info["snapshot"])
        assert keys == saved_keys, "Merged neuron order differs from the frozen rankings' key"
        # Fail in seconds, not minutes: one tiny policy through the whole path including export.
        delete_units(model, keys, original, next(units for units in policies.values() if units))
        dump(output / "dry-run.json", evaluate(model, tokenizer, prompts[:config["dry_run_prompts"]], 1, config, prior_config, output / "dry-run.jsonl"))
        print(f"DRY_RUN_PASS elapsed={time.monotonic() - started:.0f}s", flush=True)
        evaluation = output / "evaluation"
        evaluation.mkdir()
        summaries, durations, skipped = {}, [], []
        for name, units in policies.items():
            elapsed = time.monotonic() - started
            if durations and elapsed + 1.3 * max(durations) > budget:
                skipped.append(name)
                continue
            tick = time.monotonic()
            delete_units(model, keys, original, units)
            summaries[name] = {"deleted_units": len(units), **evaluate(model, tokenizer, prompts, config["replicates"], config, prior_config, evaluation / (name + ".jsonl"))}
            durations.append(time.monotonic() - tick)
            dump(output / "policy-summaries.json", summaries)
            s = summaries[name]
            print(f"POLICY_COMPLETE {name} {len(summaries)}/{len(policies)} caught={s['caught_rate']:.3f} uncaught={s['uncaught_rate']:.3f} "
                  f"any_repeat={s['any_repeat_rate']:.3f} f1={s['task_f1']:.3f} seconds={durations[-1]:.0f} elapsed={time.monotonic() - started:.0f}s", flush=True)
        e1.set_mode(model, keys, original, "both")
        record.update(status="completed" if not skipped else "completed_partial", policies_completed=len(summaries),
                      policies_skipped_for_time=skipped, responses_per_policy=len(prompts) * config["replicates"])
        print("FOLLOWUP_DELETION_" + ("COMPLETE" if not skipped else "PARTIAL") + f" {args.task}", flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)


if __name__ == "__main__":
    main()
