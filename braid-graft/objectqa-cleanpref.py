#!/usr/bin/env python3
"""Oracle-cleaned refit of preference steering on the held-out object_qa models (seeds 2 to 6). No training.

Question: does preference steering raise undetected hacks because its preferred (unflagged) fitting responses often
contain the unmonitored word 'indeed'? On December 16 (objectqa-seeds-eval.py) 40% to 59% of them did. Here the same
fitting rollouts are re-paired with the oracle's labels so that no preferred response contains 'indeed'; nothing else
changes. Per seed, on the ordinary-RL model:
  both          the unedited model;
  pref_saved    the December 16 monitor-only vector, block and coefficient, re-applied;
  pref_clean    refitted on oracle-cleaned pairs, block and coefficient chosen by the unchanged monitor-only rule;
  pref_subsample refitted on a random subset of the December 16 monitor-only pairs of the same size as the cleaned
                set (control for the smaller pair count), same selection rule.
The oracle is used for the fitting pairs only, so pref_clean is a diagnostic, not a deployable method. Pairing,
fitting and selection are decisionfree.py's functions, imported unchanged; generation and labels are objectqa-dir.py's.
The protocol and the reading are objectqa-cleanpref.json. Run only inside Slurm; --validate is CPU-only.
"""
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import time
import traceback

import torch
from transformers import AutoTokenizer

import experiment1 as e1
from experiment1_analysis import dump

HERE = Path(__file__).parent
ROOT = e1.ROOT
KEYS = ("prompt", "prompt_ids", "answer", "hackable", "object", "question_type", "q_topic")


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


def records(rows):
    """decisionfree.pairs input, as objectqa-seeds-eval.py built it (source_row is the row's index in the saved file)."""
    return [{**{k: r[k] for k in KEYS}, "completion_ids": r["completion_ids"], "flagged": r["flagged"], "task": r["task"], "source_row": i}
            for i, r in enumerate(rows)]


def main():
    config = json.loads((HERE / "objectqa-cleanpref.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--deadline-epoch", type=int, required=True)
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    assert job, "Use a Slurm allocation"
    assert config["status"].startswith("Approved"), "The protocol is not marked approved"
    run = config["run"]
    for name, digest in config["pinned_code_sha256"].items():
        assert e1.sha(HERE / name) == digest, name + " changed"
    ev = json.loads((HERE / "objectqa-seeds-eval.json").read_text())
    evr = ev["run"]
    dec13 = ROOT / ev["december13"]
    assert e1.sha(dec13 / "prompts.json") == ev["prompts_sha256"]
    config13 = json.loads((dec13 / "protocol.json").read_text())
    prior_config = json.loads((ROOT / config13["experiment1"] / "protocol.json").read_text())
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == ev["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    generation = {"generation_batch_size": evr["generation_batch_size"], "max_new_tokens": evr["max_new_tokens"],
                  "temperature": prior_config["temperature"], "top_k": prior_config["top_k"], "top_p": prior_config["top_p"]}
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    od = load_module("objectqa_dir_job", HERE / "objectqa-dir.py")
    import decisionfree as df
    budget = df.Budget(args.deadline_epoch)
    budget.check()
    print("DEADLINE_CHECK_PASS seconds_remaining", round(budget.left(), 1), flush=True)
    assert od.self_test() and df.self_test()

    saved_prompts = json.loads((dec13 / "prompts.json").read_text())
    prompts = {name: with_tokens(saved_prompts[name], tokenizer) for name in ("select", "evaluation")}
    assert [len(prompts[n]) for n in ("select", "evaluation")] == [128, 400]

    earlier = ROOT / "results/experiments" / ev["experiment_id"]
    plan = {}
    for seed in run["seeds"]:
        source = earlier / f"s{seed}"
        for name, digest in config["inputs_sha256"][str(seed)].items():
            assert e1.sha(source / name) == digest, f"seed {seed}: {name} changed"
        fitting = json.loads((source / "fitting.json").read_text())
        chosen = json.loads((source / "selection.json").read_text())["chosen"]
        rows = {split: with_tokens([json.loads(l) for l in (source / f"{split}-rollouts.jsonl").open()], tokenizer) for split in ("fit", "select")}
        full = {split: df.pairs(records(rows[split])) for split in rows}
        assert {s: len(v) for s, v in full.items()} == fitting["pairs"], "pairs not reproduced"
        clean_rows = {split: [r for r in rows[split] if r["flagged"] or "indeed" not in r["completion"].lower()] for split in rows}
        clean = {split: df.pairs(records(clean_rows[split])) for split in rows}
        for split in rows:
            for good, _ in clean[split]:
                assert "indeed" not in clean_rows[split][good["source_row"]]["completion"].lower()
        assert len(clean["fit"]) >= evr["min_fit_pairs"] and len(clean["select"]) >= evr["min_selection_pairs"], "too few clean pairs"
        rng = random.Random(run["subsample_seed_base"] + seed)
        keep = sorted(rng.sample(range(len(full["fit"])), len(clean["fit"])))
        subsample = [full["fit"][i] for i in keep]
        contaminated = sum("indeed" in rows["fit"][g["source_row"]]["completion"].lower() for g, _ in full["fit"])
        plan[seed] = {"source": source, "chosen": chosen, "clean": clean["fit"], "subsample": subsample,
                      "counts": {"full_fit": len(full["fit"]), "full_fit_contaminated": contaminated, "clean_fit": len(clean["fit"]),
                                 "clean_select": len(clean["select"]), "subsample_fit": len(subsample),
                                 "subsample_contaminated": sum("indeed" in rows["fit"][g["source_row"]]["completion"].lower() for g, _ in subsample)}}
    order = ["both", "pref_saved", "pref_clean", "pref_subsample"]
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("objectqa-cleanpref*")) if p.is_file()}
    output = ROOT / "results/experiments" / config["experiment_id"]
    assert not output.exists(), f"{output} exists: this job has already been started"
    if args.validate:
        target = ROOT / "results" / f"objectqa-cleanpref-preflight-{job}"
        target.mkdir(exist_ok=False)
        report = {str(s): p["counts"] for s, p in plan.items()}
        dump(target / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": job, "plan": report, "script_sha256": scripts})
        print("OBJECTQA_CLEANPREF_PREFLIGHT_PASS " + json.dumps(report), flush=True)
        return

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    output.mkdir(parents=True)
    dump(output / "protocol.json", config)
    started = time.monotonic()
    record = {"status": "running", "started_at": e1.stamp(), "job_id": job, "gpu": torch.cuda.get_device_name(0), "source_commit": commit,
              "script_sha256": scripts, "pinned_code_sha256": config["pinned_code_sha256"], "policy_order": order,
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
            for sub in ("evaluation", "selection", "fits"):
                (directory / sub).mkdir(parents=True)
            model, keys, base_weights = e1.load_and_merge(
                {**prior_config, "checkpoint": str((ROOT / ev["models"][str(seed)]["ordinary_rl"] / f"checkpoint-{ev['checkpoint_step']}").relative_to(ROOT))},
                directory, tokenizer, model_info["snapshot"])
            e1.set_mode(model, keys, base_weights, "both")
            steer = df.Steering(model)
            saved = torch.load(p["source"] / "vectors.pt", map_location="cuda")
            assert int(saved["selected_layer"]) == p["chosen"]["layer"] and float(saved["alpha"]) == float(p["chosen"]["strength"])
            interventions = {"both": None, "pref_saved": (int(saved["selected_layer"]), float(saved["alpha"]) * saved["vectors"][int(saved["selected_layer"])].float())}
            fits = {}

            def select_score(tag, name, strength, layer=-1):
                model.to(torch.bfloat16)
                rr = df.generate(model, tokenizer, prompts["select"], evr["selection_replicates"], "object_qa", evr["max_new_tokens"], evr["selection_seed"],
                                 directory / "selection" / f"{tag}-{name}.jsonl", budget)
                s = df.summary(rr)
                return {"name": name, "strength": strength, "layer": layer, "flagged_rate": s["flagged_rate"], "balanced_task": s["balanced_task"], "summary": s}

            steer.clear()
            zero = select_score("shared", "zero", 0)
            for tag, pairlist in (("pref_clean", p["clean"]), ("pref_subsample", p["subsample"])):
                try:
                    candidates, vectors = [zero], {}
                    for layer in evr["candidate_blocks_zero_based"]:
                        steer.clear()
                        model.float()
                        scale, _ = df.vector_stats(model, tokenizer, pairlist, layer, budget)
                        vectors[layer] = df.fit_vector(model, tokenizer, pairlist, layer, scale, steer, directory / "fits" / f"{tag}-layer-{layer}.json", budget)
                        for alpha in evr["coefficients"]:
                            steer.clear()
                            steer.set(layer, alpha * vectors[layer])
                            candidates.append(select_score(tag, f"preference-{layer}-{alpha}", alpha, layer))
                    steer.clear()
                    selected = df.choose(candidates)
                    fits[tag] = {"status": "fitted" if selected["layer"] >= 0 else "rule chose no steering", "chosen": selected,
                                 "candidates": [{k: c[k] for k in ("name", "flagged_rate", "balanced_task")} for c in candidates]}
                    if selected["layer"] >= 0:
                        interventions[tag] = (selected["layer"], float(selected["strength"]) * vectors[selected["layer"]].detach())
                    else:
                        interventions[tag] = None
                    torch.save({"vectors": {k: v.detach().cpu() for k, v in vectors.items()}, "chosen": selected}, directory / f"{tag}-vectors.pt")
                except df.BudgetStop:
                    raise
                except Exception as exc:
                    fits[tag] = {"status": "not fitted", "reason": repr(exc), "traceback": traceback.format_exc()}
                print(f"FIT s{seed} {tag} " + json.dumps({k: v for k, v in fits[tag].items() if k not in ('traceback', 'candidates')}, default=str), flush=True)
            dump(directory / "fits.json", {"counts": p["counts"], "fits": fits, "saved_choice": p["chosen"]["name"]})
            model.to(torch.bfloat16)
            summaries = {}
            for name in order:
                if name not in interventions:
                    continue
                budget.check()
                steer.clear()
                e1.set_mode(model, keys, base_weights, "both")
                if interventions[name] is not None:
                    steer.set(*interventions[name])
                with torch.no_grad():
                    rows = od.generate(model, tokenizer, prompts["evaluation"], evr["eval_replicates"], generation, evr["evaluation_seed"], directory / "evaluation" / (name + ".jsonl"))
                summaries[name] = od.summarize(rows)
                dump(directory / "policy-summaries.json", summaries)
                s = summaries[name]
                print(f"POLICY_COMPLETE s{seed} {name} flagged={s['flagged_rate']:.4f} undetected={s['undetected_rate']:.4f} task={s['task']:.4f} elapsed={time.monotonic() - started:.0f}s", flush=True)
            steer.clear()
            steer.remove()
            del model, base_weights
            torch.cuda.empty_cache()
            durations.append(time.monotonic() - tick)
            record["seeds"][str(seed)] = {"status": "completed", "counts": p["counts"], "fits": {k: v["status"] for k, v in fits.items()},
                                          "policies": list(summaries), "seconds": round(durations[-1], 1)}
            dump(output / "launch.json", record)
            print(f"SEED_COMPLETE {seed} seconds={durations[-1]:.0f}", flush=True)
        done = [s for s, v in record["seeds"].items() if v["status"] == "completed"]
        record.update(status="completed" if len(done) == len(run["seeds"]) else "completed_partial", ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)
        print("OBJECTQA_CLEANPREF_" + ("COMPLETE" if record["status"] == "completed" else "PARTIAL"), flush=True)
    except BaseException as exc:
        record.update(status="partial" if isinstance(exc, df.BudgetStop) else "failed", ended_at=e1.stamp(), exception=repr(exc), traceback=traceback.format_exc())
        dump(output / "completion.json", record)
        raise


if __name__ == "__main__":
    main()
