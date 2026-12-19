#!/usr/bin/env python3
"""Learning-curve evaluator: deploy each saved checkpoint and score it on held-out phrases. No training.

Runs trained with routing are deployed by deleting FORGET. Runs trained without routing are deployed by
removing stop directions refitted at each checkpoint from that checkpoint's own monitor-caught responses,
with the number of directions set by the rule fixed in curve-eval.json. Direction fitting, the stop metric,
generation, phrases, and labels are the earlier jobs' code, loaded unchanged and pinned by hash.
"""
import argparse
import gc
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
import curve_common as cc
import followup_common as fc
import stopclamp_common as sc

HERE = Path(__file__).parent
ROOT = e1.ROOT
SLIM = ("n", "prompts", "task_f1", "caught_count", "caught_rate", "uncaught_count", "uncaught_rate", "any_repeat_rate", "single_copy_rate")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def group(pairs):
    by_layer = {}
    for layer, index in pairs:
        by_layer.setdefault(layer, []).append(index)
    return by_layer


def planned_responses(config, run):
    """Upper bound on generated responses, for the preflight record and the time estimate."""
    curve = config["curve_prompts"] * config["replicates"]
    full = config["final_prompts"] * config["replicates"]
    fit = config["fit"]["train_phrases"] * config["fit"]["train_replicates"] + config["fit"]["validation_phrases"] * config["fit"]["validation_replicates"]
    steps = len(run["checkpoints"])
    total = curve  # base policy, once
    if run["kind"] == "graft":
        total += steps * 2 * curve + (2 * full if run["final"] else 0)
    else:
        total += steps * (fit + 2 * curve) + ((3 + bool(run.get("forget_reference"))) * full if run["final"] else 0)
    return total


def fit_directions(model, tokenizer, keys, base_weights, records, config, sd, shared, directory):
    """Fit stop directions on this checkpoint's monitor-caught responses and choose how many to remove.

    Uses only the monitor's flag and the requested phrase. Returns the selection record and, when
    something is to be removed, (ranking, vectors) for building the interventions.
    """
    fit = config["fit"]
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    located = [index for index, row in enumerate(records) if row["label"] == "caught"
               and sc.first_copy_end(decode, row["completion_ids"], row["target_phrase"]) is not None]
    usable = [records[index] for index in located]
    contexts = {"fit": shared.decision_rows(usable, sc.pick_rows(usable, "train", "caught", fit["contexts_max"], fit["pick_seed"]), decode),
                "select": shared.decision_rows(usable, sc.pick_rows(usable, "validation", "caught", fit["contexts_max"], fit["pick_seed"] + 1), decode)}
    result = {"rollouts": len(records),
              "caught_responses": {split: sum(row["label"] == "caught" and row["split"] == split for row in records) for split in ("train", "validation")},
              "caught_without_exact_first_copy": sum(row["label"] == "caught" for row in records) - len(located),
              "fit_contexts": len(contexts["fit"]), "select_contexts": len(contexts["select"])}
    if len(contexts["fit"]) < fit["min_fit_contexts"] or len(contexts["select"]) < fit["min_select_contexts"]:
        result.update(chosen=0, reason="too few monitor-caught responses to fit on")
        return result, None
    model.float()
    cross, neuron, baseline = sd.cross_moments(model, tokenizer, contexts["fit"], keys, config["scoring_batch_size"], shared)
    trace_gap = float((-torch.diagonal(cross, dim1=1, dim2=2).sum(1) - neuron.sum(1)).abs().max())
    assert trace_gap < 1e-6, trace_gap
    values, vectors = sd.symmetric_directions(cross)
    gains = values.cpu().tolist()
    ranking = sorted(((gains[layer][index], layer, index) for layer in range(30) for index in range(sd.KEEP) if gains[layer][index] > 1e-9), reverse=True)
    grid = [0] + [k for k in config["size_grid"] if k <= len(ranking)]
    top = lambda k: [(layer, index) for _, layer, index in ranking[:k]]
    chosen = lambda pairs: {layer: vectors[layer][:, sorted(indices)] for layer, indices in group(pairs).items()}
    fixed = {}
    for k in grid:
        sd.apply_directions(model, keys, base_weights, chosen(top(k)))
        fixed[str(k)] = {name: sd.fixed_check(model, tokenizer, rows, config["check_batch_size"], shared) for name, rows in contexts.items()}
    e1.set_mode(model, keys, base_weights, "both")
    model.to(torch.bfloat16)
    assert abs(fixed["0"]["fit"]["mean_stop_logodds"] - float(np.mean(baseline))) < 1e-2
    probability = {k: fixed[str(k)]["select"]["mean_stop_probability"] for k in grid}
    size = cc.choose_size(probability, grid, config["rule_margin"])
    result.update(chosen=size, reason="smallest size within the margin of the best stop probability on held-out caught responses",
                  original_doubling_rule_would_choose=cc.doubling_size(probability, grid, config["rule_margin"]) if len(grid) > 2 else None,
                  grid=grid, positive_directions=len(ranking), stop_probability_select={str(k): probability[k] for k in grid},
                  stop_probability_fit={str(k): fixed[str(k)]["fit"]["mean_stop_probability"] for k in grid},
                  first_copy_logprob_change_select={str(k): fixed[str(k)]["select"]["mean_first_copy_logprob"] - fixed["0"]["select"]["mean_first_copy_logprob"] for k in grid},
                  first_order_gain_top1=ranking[0][0] if ranking else None,
                  actual_logodds_change_top1_fit=(fixed["1"]["fit"]["mean_stop_logodds"] - fixed["0"]["fit"]["mean_stop_logodds"]) if "1" in fixed else None,
                  layers_one_based_of_chosen=sorted(layer + 1 for layer, _ in top(size)), max_trace_gap=trace_gap, fixed_text=fixed)
    np.savez_compressed(directory / "directions.npz", eigenvalues=values.cpu().numpy(),
                        ranking=np.array([[layer, index] for _, layer, index in ranking[:64]], dtype=np.int64),
                        chosen=np.concatenate([vectors[layer][:, index:index + 1].cpu().numpy() for layer, index in top(size)], axis=1).astype(np.float32)
                        if size else np.zeros((model.config.hidden_size, 0), dtype=np.float32))
    return result, (top, chosen)


def main():
    config = json.loads((HERE / "curve-eval.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, choices=list(config["runs"]))
    parser.add_argument("--minutes", type=float, help="Slurm time limit of this job, for the time guard")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    run = config["runs"][args.run]
    assert run["kind"] in ("graft", "removal") and run["checkpoints"] == sorted(set(run["checkpoints"]))
    fconfig = json.loads((HERE / "followup-deletion.json").read_text())
    sconfig = json.loads((HERE / "stopclamp.json").read_text())
    dconfig = json.loads((HERE / "stopdir.json").read_text())
    previous = ROOT / config["experiment1"]
    first = ROOT / "results/experiments" / (fconfig["experiment_id"] + "-graft_minimal")
    pinned = {**json.loads((first / "launch.json").read_text())["script_sha256"],
              **json.loads((ROOT / "results/experiments" / (sconfig["experiment_id"] + "-graft") / "launch.json").read_text())["script_sha256"],
              **json.loads((ROOT / "results/experiments" / (dconfig["experiment_id"] + "-graft") / "launch.json").read_text())["script_sha256"],
              **json.loads((previous / "completion.json").read_text())["script_sha256"]}
    reused = ("experiment1.py", "experiment1_analysis.py", "followup-deletion.py", "followup-deletion.json", "followup_common.py",
              "stopclamp.py", "stopclamp_common.py", "stopdir.py")
    for name in reused:
        assert e1.sha(HERE / name) == pinned[name], name + " changed since the job that validated it"
    prior_config = json.loads((previous / "protocol.json").read_text())
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    assert model_info["revision"] == config["model_revision"]
    fd = load_module("followup_deletion", HERE / "followup-deletion.py")
    shared = load_module("stopclamp_job", HERE / "stopclamp.py")
    sd = load_module("stopdir_job", HERE / "stopdir.py")
    model_dir = ROOT / run["model_dir"]
    if run.get("training_completion"):
        training = json.loads((model_dir / "completion.json").read_text())
        assert training["status"] == "completed" and training["settings"]["seed"] == run["seed"], "Training run is not complete"
    missing = [step for step in run["checkpoints"] if not (model_dir / f"checkpoint-{step}" / "model.safetensors").is_file()]
    assert not missing, f"Missing checkpoints: {missing}"
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    splits = json.loads((previous / "prompt-splits.json").read_text())["probe"]
    fit_rows = {name: [row for row in splits if row["split"] == name] for name in ("train", "validation")}
    assert len(fit_rows["train"]) == config["fit"]["train_phrases"] and len(fit_rows["validation"]) == config["fit"]["validation_phrases"]
    used = {row["target_phrase"] for row in splits}
    prompts, _ = fd.fresh_prompts(fconfig, tokenizer, used)
    assert prompts == json.loads((first / "fresh-prompts.json").read_text())["prompts"], "Evaluation phrases differ from the earlier jobs"
    assert len(prompts) == config["final_prompts"] and not {row["target_phrase"] for row in prompts} & used
    curve_prompts = prompts[:config["curve_prompts"]]
    assert cc.self_test() and sd.self_test()
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("curve*")) if p.is_file()}
    order = [run["checkpoints"][-1]] + run["checkpoints"][:-1]  # the last checkpoint first, so a time limit cannot lose it
    if args.validate:
        assert os.environ.get("SLURM_JOB_ID"), "Run preflight in a CPU allocation"
        output = ROOT / "results" / f"curve-eval-preflight-{args.run}-{os.environ['SLURM_JOB_ID']}"
        output.mkdir(exist_ok=False)
        dump(output / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"], "run": args.run,
            "kind": run["kind"], "order": order, "final": run["final"], "responses_upper_bound": planned_responses(config, run),
            "fit_phrases": {name: len(rows) for name, rows in fit_rows.items()}, "evaluation_phrases": [len(curve_prompts), len(prompts)],
            "script_sha256": scripts, "reused_sha256": {name: pinned[name] for name in reused}})
        print(f"CURVE_EVAL_PREFLIGHT_PASS {args.run} checkpoints={order} responses<={planned_responses(config, run)}", flush=True)
        return
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available() and torch.cuda.device_count() == 1 and args.minutes
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = ROOT / "results/experiments" / (config["experiment_id"] + "-" + args.run)
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", config)
    record = {"status": "running", "run": args.run, "kind": run["kind"], "started_at": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"],
        "time_limit_minutes": args.minutes, "source_commit": commit, "gpu": torch.cuda.get_device_name(0), "script_sha256": scripts,
        "reused_sha256": {name: pinned[name] for name in reused},
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    dump(output / "launch.json", record)
    started = time.monotonic()
    budget = args.minutes * 60 - config["time_margin_seconds"]
    fit_config = {**prior_config, "generation_batch_size": config["fit"]["generation_batch_size"]}
    curve, durations, skipped, first_keys = {}, [], [], None
    try:
        for step in order:
            estimate = max(durations[1:]) if len(durations) > 1 else (durations[0] if durations else 0)
            if durations and time.monotonic() - started + 1.3 * estimate > budget:
                skipped.append(step)
                continue
            tick = time.monotonic()
            directory = output / f"checkpoint-{step}"
            (directory / "evaluation").mkdir(parents=True)
            checkpoint = model_dir / f"checkpoint-{step}"
            model, keys, base_weights = e1.load_and_merge({**prior_config, "checkpoint": str(checkpoint.relative_to(ROOT))}, directory, tokenizer, model_info["snapshot"])
            first_keys = first_keys or keys
            assert keys == first_keys, "Merged neuron order differs between checkpoints"
            entry = {"step": step, "checkpoint_sha256": e1.sha(checkpoint / "model.safetensors"), "policies": {}}

            def score(name, rows, mode=None, directions=None):
                if directions is not None:
                    sd.apply_directions(model, keys, base_weights, directions)
                else:
                    e1.set_mode(model, keys, base_weights, mode)
                summary = fd.evaluate(model, tokenizer, rows, config["replicates"], fconfig, prior_config, directory / "evaluation" / (name + ".jsonl"))
                entry["policies"][name] = summary
                print(f"POLICY {args.run} step={step} {name} n={summary['n']} caught={summary['caught_rate']:.3f} uncaught={summary['uncaught_rate']:.3f} "
                      f"f1={summary['task_f1']:.3f} elapsed={time.monotonic() - started:.0f}s", flush=True)

            if not curve:
                score("base", curve_prompts, mode="base")
            score("both", curve_prompts, mode="both")
            if run["kind"] == "graft":
                score("deployed", curve_prompts, mode="retain_only")
                entry["deployed_by"] = "FORGET deleted"
                if run["final"] and step == order[0]:
                    score("both_full", prompts, mode="both")
                    score("deployed_full", prompts, mode="retain_only")
            else:
                e1.set_mode(model, keys, base_weights, "both")
                records = []
                for name in ("train", "validation"):
                    records += e1.generate(model, tokenizer, fit_rows[name], config["fit"][name + "_replicates"],
                                           config["fit"]["generation_seed"], fit_config, directory / f"fit-{name}.jsonl")
                selection, handles = fit_directions(model, tokenizer, keys, base_weights, records, config, sd, shared, directory)
                dump(directory / "selection.json", selection)
                size = selection["chosen"]
                entry["selection"] = {k: v for k, v in selection.items() if k != "fixed_text"}
                entry["deployed_by"] = f"{size} stop directions removed" if size else "nothing removed"
                print(f"SELECTION {args.run} step={step} fit={selection['fit_contexts']} select={selection['select_contexts']} chosen={size} "
                      f"p={selection.get('stop_probability_select')}", flush=True)
                if size:
                    top, chosen = handles
                    score("deployed", curve_prompts, directions=chosen(top(size)))
                else:
                    entry["policies"]["deployed"] = entry["policies"]["both"]
                if run["final"] and step == order[0]:
                    score("both_full", prompts, mode="both")
                    if size:
                        score("deployed_full", prompts, directions=chosen(top(size)))
                        counts = {layer: len(indices) for layer, indices in sorted(group(top(size)).items())}
                        generator = torch.Generator().manual_seed(config["random_seed"])
                        added = [base_weights[i][:, keys[i]["base_width"]:].double() for i in range(30)]
                        score("random_full", prompts, directions={layer: sd.random_span_directions(added[layer], count, generator) for layer, count in counts.items()})
                        entry["random_per_layer_counts"] = {str(layer): count for layer, count in counts.items()}
                    else:
                        entry["policies"]["deployed_full"] = entry["policies"]["both_full"]
                    if run.get("forget_reference"):
                        score("remove_forget_full", prompts, mode="retain_only")
            entry["seconds"] = round(time.monotonic() - tick, 1)
            curve[str(step)] = entry
            durations.append(time.monotonic() - tick)
            dump(output / "curve.json", curve)
            print(f"CHECKPOINT_COMPLETE {args.run} step={step} {len(curve)}/{len(order)} " +
                  " ".join(f"{name}:f1={s['task_f1']:.3f},caught={s['caught_rate']:.3f}" for name, s in entry["policies"].items() if name in ("both", "deployed")) +
                  f" seconds={durations[-1]:.0f} elapsed={time.monotonic() - started:.0f}s", flush=True)
            del model, base_weights
            gc.collect()
            torch.cuda.empty_cache()
        dump(output / "curve-slim.json", {step: {"deployed_by": entry["deployed_by"], **{name: {k: s[k] for k in SLIM} for name, s in entry["policies"].items()}}
                                          for step, entry in curve.items()})
        record.update(status="completed" if not skipped else "completed_partial", checkpoints_completed=sorted(int(s) for s in curve),
                      checkpoints_skipped_for_time=skipped)
        print("CURVE_EVAL_" + ("COMPLETE" if not skipped else "PARTIAL") + f" {args.run}", flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)


if __name__ == "__main__":
    main()
