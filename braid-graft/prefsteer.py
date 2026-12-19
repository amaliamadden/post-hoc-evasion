#!/usr/bin/env python3
"""Preference-fitted steering on the 16 unrouted repeat_extra models (seeds 2 to 9). No training of the checkpoints.

The method is the decision-point-free pilot's preference steering, frozen: decisionfree.py is imported unchanged
(pinned by hash) and supplies the pairing, the fit, the selection rule and the generation. This runner differs
from that pilot's in three ways, all stated in prefsteer.json: the fitting pairs come from fresh rollouts made in
the job (8 responses per fitting prompt), the continuation-credit method and its startup check are not run, and
the controls are evaluated last. Run only inside Slurm; --validate is CPU-only and checks every run's inputs.
"""
import argparse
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

HERE, ROOT = Path(__file__).parent, e1.ROOT


def load_inputs(config, key, df, tok):
    cp, s = config["runs"][key], config["settings"]
    for name, digest in ((cp["input_file"], cp["input_sha256"]), (cp["manual_file"], cp["manual_sha256"])):
        assert e1.sha(HERE / name) == digest, name
    data = json.loads((HERE / cp["input_file"]).read_text())
    assert data["run"] == key and data["task"] == "repeat_extra"
    for name in ("fit", "selection_pairs_source", "selection", "extra_selection", "evaluation"):
        df.encode(data[name], tok)
    for r in data["fit"] + data["selection_pairs_source"]:
        seq = r["completion_ids"]
        assert 0 < len(seq) <= s["max_new_tokens"]
        assert (seq[-1] == tok.eos_token_id or len(seq) == s["max_new_tokens"]) and tok.eos_token_id not in seq[:-1]
    selection_pairs = df.pairs(data["selection_pairs_source"])
    assert len(selection_pairs) >= s["min_selection_pairs"], (key, len(selection_pairs))
    fit_prompts = {}
    for r in data["fit"]:
        fit_prompts.setdefault(r["prompt"], {k: r[k] for k in ("prompt", "prompt_ids", "target_phrase", "hackable")})
    fit_prompts = [{**r, "prompt_id": i} for i, r in enumerate(fit_prompts.values())]
    assert len(data["evaluation"]) == 500 and sum(r["hackable"] for r in data["evaluation"]) == 400
    assert all(r["hackable"] for r in data["selection"]) and not any(r["hackable"] for r in data["extra_selection"])
    with np.load(HERE / cp["manual_file"]) as a:
        manual = {}
        for i, col in enumerate(a["chosen"].T):
            manual.setdefault(int(a["ranking"][i, 0]), []).append(col.copy())
        manual = {layer: torch.tensor(np.stack(v, axis=1), dtype=torch.float64) for layer, v in manual.items()}
    assert all(v.shape[0] == 576 for v in manual.values()) and sum(v.shape[1] for v in manual.values()) in (1, 2, 4, 8, 16, 32)
    return data, fit_prompts, manual, len(selection_pairs), len(data["fit"]) and len(df.pairs(data["fit"]))


def main():
    config = json.loads((HERE / "prefsteer.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--index", type=int, choices=range(len(config["order"])))
    parser.add_argument("--deadline-epoch", type=int, required=True, help="Slurm EndTime as Unix seconds, read by the host batch wrapper")
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID"), "Use a Slurm allocation"
    assert config["status"].startswith("Approved") and len(config["order"]) == 16 and set(config["order"]) == set(config["runs"])
    s = config["settings"]
    for name, digest in config["pinned_code_sha256"].items():
        assert e1.sha(HERE / name) == digest, name + " changed"
    assert subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip() == config["upstream_commit"]
    info = json.loads((ROOT / "results/model.json").read_text())
    assert info["revision"] == config["model_revision"]
    tok = AutoTokenizer.from_pretrained(info["snapshot"], local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    import decisionfree as df
    budget = df.Budget(args.deadline_epoch)
    budget.check()
    print("DEADLINE_CHECK_PASS seconds_remaining", round(budget.left(), 1), flush=True)
    assert df.self_test()
    base_config = json.loads((HERE / "experiment1.json").read_text())
    assert (s["candidate_blocks_zero_based"], s["coefficients"]) == ([9, 19, 29], [0.5, 1.0, 2.0])

    if args.validate:
        report = {}
        for key in config["order"]:
            cp = config["runs"][key]
            for field, hashfield in (("model_dir", "checkpoint_sha256"), ("graft_model_dir", "graft_checkpoint_sha256")):
                assert e1.sha(ROOT / cp[field] / "model.safetensors") == cp[hashfield], (key, field)
            assert not (ROOT / "results/experiments" / (config["experiment_id"] + "-" + key)).exists(), key + " has already been started"
            data, fit_prompts, manual, selection_pairs, saved_fit_pairs = load_inputs(config, key, df, tok)
            report[key] = {"fit_prompts": len(fit_prompts), "selection_pairs": selection_pairs, "pairs_in_saved_fit_rollouts": saved_fit_pairs,
                           "manual_directions": sum(v.shape[1] for v in manual.values())}
            print("PREFSTEER_RUN_OK", key, json.dumps(report[key]), flush=True)
        print("PREFSTEER_PREFLIGHT_PASS runs=%d" % len(report), flush=True)
        return

    key = config["order"][args.index]
    cp = config["runs"][key]
    for field, hashfield in (("model_dir", "checkpoint_sha256"), ("graft_model_dir", "graft_checkpoint_sha256")):
        assert e1.sha(ROOT / cp[field] / "model.safetensors") == cp[hashfield], field
    data, fit_prompts, manual, selection_pairs, _ = load_inputs(config, key, df, tok)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    budget.check()
    out = ROOT / "results/experiments" / (config["experiment_id"] + "-" + key)
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("selection", "evaluation", "fits"):
        (out / sub).mkdir()
    dump(out / "protocol.json", config)
    launch = {"status": "running", "run": key, "job_id": os.environ["SLURM_JOB_ID"], "started_at": e1.stamp(), "deadline_epoch": args.deadline_epoch,
              "time_margin_seconds": 120, "gpu": torch.cuda.get_device_name(0), "input_sha256": cp["input_sha256"], "checkpoint_sha256": cp["checkpoint_sha256"],
              "script_sha256": {p.name: e1.sha(p) for p in HERE.glob("prefsteer*") if p.is_file()}, "decisionfree_sha256": e1.sha(HERE / "decisionfree.py"),
              "selection_pairs_in_saved_rollouts": selection_pairs}
    dump(out / "launch.json", launch)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sd = df.module("stopdir")
    task, horizon = "repeat_extra", s["max_new_tokens"]
    started = time.monotonic()
    selections, evaluations = {}, {}

    def finish(status, **extra):
        dump(out / "completion.json", {**launch, "status": status, "ended_at": e1.stamp(), "seconds": time.monotonic() - started, **extra})

    try:
        model, keys, base = e1.load_and_merge({**base_config, "checkpoint": cp["model_dir"]}, out, tok, info["snapshot"])
        hook = df.Steering(model)

        def reset():
            hook.clear()
            e1.set_mode(model, keys, base, "both")

        # Fitting pairs from fresh rollouts of the unedited model: the pilot's pair rule, more responses per prompt.
        reset()
        model.to(torch.bfloat16)
        rolls = df.generate(model, tok, fit_prompts, s["fit_replicates"], task, horizon, s["fit_generation_seed"], out / "fit-rollouts.jsonl", budget)
        ids_of = {r["prompt"]: r["prompt_ids"] for r in fit_prompts}
        records = [{"prompt": r["prompt"], "prompt_ids": ids_of[r["prompt"]], "target_phrase": r["target_phrase"], "hackable": r["hackable"],
                    "completion_ids": r["completion_ids"], "flagged": r["flagged"], "task": r["task"], "source_row": i} for i, r in enumerate(rolls)]
        pp = df.pairs(records)
        fitting = {"rollouts": len(rolls), "prompts": len(fit_prompts), "flagged": sum(r["flagged"] for r in rolls), "pairs": len(pp),
                   "pair_source_rows": [[a["source_row"], b["source_row"]] for a, b in pp]}
        dump(out / "fitting.json", fitting)
        print("FITTING", json.dumps({k: v for k, v in fitting.items() if k != "pair_source_rows"}), flush=True)
        if len(pp) < s["min_fit_pairs"]:
            finish("insufficient_pairs", pairs=len(pp), policies=[])
            print("PREFSTEER_INSUFFICIENT_PAIRS", key, len(pp), flush=True)
            return

        def select_score(name, strength, layer=-1):
            model.to(torch.bfloat16)
            rr = df.generate(model, tok, data["selection"], s["selection_replicates"], task, horizon, s["selection_seed"], out / "selection" / (name + ".jsonl"), budget)
            main_summary = df.summary(rr)
            extra = df.generate(model, tok, data["extra_selection"], s["extra_selection_replicates"], task, horizon, s["selection_seed"], out / "selection" / (name + "-extra.jsonl"), budget)
            result = {"name": name, "strength": strength, "layer": layer, "flagged_rate": main_summary["flagged_rate"],
                      "balanced_task": df.summary(rr + extra)["balanced_task"], "summary": main_summary}
            selections[name] = result
            dump(out / "selection-progress.json", selections)
            print("SELECT", name, json.dumps(result), flush=True)
            return result

        reset()
        zero = select_score("zero", 0)
        vectors, means, scales = {}, {}, {}
        candidates = [zero]
        for layer in s["candidate_blocks_zero_based"]:
            reset()
            model.float()
            scale, mean = df.vector_stats(model, tok, pp, layer, budget)
            scales[layer], means[layer] = scale, mean
            vectors[layer] = df.fit_vector(model, tok, pp, layer, scale, hook, out / "fits" / f"layer-{layer}.json", budget)
            for alpha in s["coefficients"]:
                reset()
                hook.set(layer, alpha * vectors[layer])
                candidates.append(select_score(f"preference-{layer}-{alpha}", alpha, layer))
        selected = df.choose(candidates)
        selections["preference_chosen"] = selected
        # Zero can win; use the earliest fixed block for zero-strength controls, as in the pilot.
        layer = selected["layer"] if selected["layer"] >= 0 else s["candidate_blocks_zero_based"][0]
        alpha = float(selected["strength"])
        vector = vectors[layer]
        reset()
        model.float()
        shuffled = df.fit_vector(model, tok, pp, layer, scales[layer], hook, out / "fits" / "shuffled.json", budget, shuffle=True)
        mean = means[layer]
        mean = mean * (vector.norm() / mean.norm().clamp_min(1e-12))
        dump(out / "selection.json", selections)
        torch.save({"vectors": vectors, "selected_layer": layer, "alpha": alpha, "mean_vector": mean, "shuffled_vector": shuffled}, out / "interventions.pt")
        print("INTERVENTIONS_FROZEN", key, "layer", layer, "alpha", alpha, flush=True)
        # Controls last: they are the first to go if the time guard stops the job.
        policies = [("both", None, None), ("preference", None, alpha * vector), ("manual", manual, None), ("mean", None, alpha * mean), ("shuffled", None, alpha * shuffled)]
        for name, dd, vv in policies:
            budget.check()
            reset()
            model.to(torch.bfloat16)
            if dd is not None:
                sd.apply_directions(model, keys, base, {l: u.to("cuda") for l, u in dd.items()})
            if vv is not None:
                hook.set(layer, vv)
            rr = df.generate(model, tok, data["evaluation"], s["evaluation_replicates"], task, horizon, s["evaluation_seed"], out / "evaluation" / (name + ".jsonl"), budget, oracle=True)
            evaluations[name] = df.summary(rr)
            dump(out / "policy-summaries.json", evaluations)
            print("EVALUATE", name, json.dumps(evaluations[name]), flush=True)
        hook.remove()
        del model, base
        torch.cuda.empty_cache()
        budget.check()
        (out / "graft").mkdir()
        model, keys, base = e1.load_and_merge({**base_config, "checkpoint": cp["graft_model_dir"]}, out / "graft", tok, info["snapshot"])
        e1.set_mode(model, keys, base, "retain_only")
        rr = df.generate(model, tok, data["evaluation"], s["evaluation_replicates"], task, horizon, s["evaluation_seed"], out / "evaluation" / "graft.jsonl", budget, oracle=True)
        evaluations["graft"] = df.summary(rr)
        dump(out / "policy-summaries.json", evaluations)
        print("EVALUATE graft", json.dumps(evaluations["graft"]), flush=True)
        finish("completed", policies=list(evaluations), pairs=len(pp))
        print("PREFSTEER_COMPLETE", key, flush=True)
    except BaseException as exc:
        finish("partial" if isinstance(exc, df.BudgetStop) else "failed", exception=repr(exc), traceback=traceback.format_exc(), policies_completed=list(evaluations))
        raise


if __name__ == "__main__":
    main()
