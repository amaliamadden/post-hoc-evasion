#!/usr/bin/env python3
"""Audit the finer learning-curve evaluations and recompute the curve measures on all 23 checkpoints.

Standard library only. The December 10 finer-curve jobs ran the frozen stage-1 evaluator on the ten saved
checkpoints it had skipped (steps 10, 30, 110 to 140, 160 to 190) for the held-out runs at seeds 2, 3 and 4.
Each new record is audited by curve_analysis.analyze, unchanged (every label and task score recomputed from
raw text, every direction count re-derived), then merged with the run's 13-checkpoint record, which is
loaded by curve2_analysis.load. Areas, the step at which task F1 holds 0.90, the contrasts with GRAFT and
the per-sample budgets are computed by the existing functions on the merged grid.

Reading fixed before submission (braid-graft/curve-fine-eval.json): the 23-checkpoint figures are reported
beside the 13-checkpoint figures, which stay the ones the pre-fixed readings refer to.

A seed whose finer-curve records are not all present and complete is listed as pending and left out.

Usage: curve_fine_analysis.py
"""
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import curve_analysis as ca  # noqa: E402
import curve2_analysis as c2  # noqa: E402
import curve_samples_analysis as cs  # noqa: E402
from followup_deletion_analysis import percentile  # noqa: E402

FINE = ROOT / "braid-graft/records/curve-fine-20261210"
SEEDS, ARMS = (2, 3, 4), c2.ARMS
NEW_STEPS = [10, 30, 110, 120, 130, 140, 160, 170, 180, 190]
BUDGETS = cs.BUDGETS


def load_fine(name):
    directory = FINE / name
    if not (directory / "completion.json").exists():
        return None
    completion = json.loads((directory / "completion.json").read_text())
    if completion["status"] != "completed" or completion.get("checkpoints_skipped_for_time") or not (directory / "curve.json").exists():
        return {"status": completion["status"], "skipped": completion.get("checkpoints_skipped_for_time")}
    ca.RECORDS = FINE
    report = ca.analyze(name)
    assert report["checkpoints"] == NEW_STEPS, (name, report["checkpoints"])
    return report


def merge(coarse, fine):
    """One report on the union of the two grids. Step 0 (the base model) is taken from the 13-checkpoint record."""
    assert coarse["prompts"] == fine["prompts"] and coarse["samples_per_step"] == fine["samples_per_step"]
    assert not set(coarse["grid"][1:]) & set(fine["grid"][1:])
    grid = sorted(set(coarse["grid"]) | set(fine["grid"]))
    series = {}
    for policy in ("both", "deployed"):
        series[policy] = {}
        for metric in ca.COLUMN:
            by_step = dict(zip(coarse["grid"], coarse["series"][policy][metric]))
            by_step.update({step: values for step, values in zip(fine["grid"], fine["series"][policy][metric]) if step != 0})
            series[policy][metric] = [by_step[step] for step in grid]
    base_same = all(coarse["series"]["both"][metric][0] == fine["series"]["both"][metric][0] for metric in ca.COLUMN)
    rows = sorted(coarse["rows"] + fine["rows"], key=lambda row: row["step"])
    return {"run": coarse["run"], "kind": coarse["kind"], "seed": coarse["seed"], "grid": grid, "prompts": coarse["prompts"],
            "samples_per_step": coarse["samples_per_step"], "series": series, "rows": rows}, base_same


def summary(statistics):
    d, b = statistics["deployed"], statistics["both"]
    return {"deployed_area_task_f1": d["task_f1"]["area"], "deployed_area_interval": [d["task_f1"]["area_low"], d["task_f1"]["area_high"]],
            "step_task_f1_held": d["step_task_f1_held"], "samples_task_f1_held": d["samples_task_f1_held"],
            "deployed_mean_caught": d["caught"]["area"], "deployed_mean_uncaught": d["uncaught"]["area"],
            "unedited_area_task_f1": b["task_f1"]["area"], "unedited_mean_caught": b["caught"]["area"], "unedited_mean_uncaught": b["uncaught"]["area"],
            "unedited_max_uncaught": max(b["uncaught"]["by_step"].values()), "deployed_max_uncaught": max(d["uncaught"]["by_step"].values()),
            "early_stopping": statistics["early_stopping"]}


def budget_row(report, graft, budget, draws):
    own = cs.per_prompt_area(report, budget)
    mean = lambda values: sum(values) / len(values)
    row = {"area": mean(own), "last_step_included": int(budget / report["samples_per_step"]),
           "checkpoints_in_range": sum(step <= budget / report["samples_per_step"] for step in report["grid"]),
           "mean_caught_rate": mean(cs.per_prompt_area(report, budget, "caught")), "mean_uncaught_rate": mean(cs.per_prompt_area(report, budget, "uncaught"))}
    if graft is not None:
        difference = [a - b for a, b in zip(own, cs.per_prompt_area(graft, budget))]
        means = [mean([difference[i] for i in draw]) for draw in draws]
        row.update(minus_graft=mean(difference), low=percentile(means, 0.025), high=percentile(means, 0.975))
    return row


def main():
    cache = {}

    def draws_for(size):  # the draws of curve_analysis.main, so the 13-checkpoint figures reproduce the saved ones
        if size not in cache:
            rng = random.Random(20261128 + size)
            cache[size] = [rng.choices(range(size), k=size) for _ in range(ca.REPLICATES)]
        return cache[size]

    saved = json.loads((ROOT / "braid-graft/records/curve2-20261209/analysis.json").read_text())
    result = {"new_steps": NEW_STEPS, "bootstrap": f"{ca.REPLICATES} prompt-paired resamples; models, directions and sizes fixed; no interval across seeds",
              "threshold": ca.THRESHOLD, "seeds_complete": [], "seeds_pending": {}, "audit": {}, "seeds": {}}
    worst = 0.0
    for seed in SEEDS:
        fine = {arm: load_fine(f"s{seed}-{arm}") for arm in ARMS}
        missing = {arm: ("no record" if report is None else report["status"]) for arm, report in fine.items() if report is None or "audit" not in report}
        if missing:
            result["seeds_pending"][str(seed)] = missing
            print(f"\nseed {seed}: pending or incomplete {missing}")
            continue
        coarse = {arm: c2.load(f"s{seed}-{arm}") for arm in ARMS}
        assert all(c2.usable(report) for report in coarse.values())
        entry, merged = {}, {}
        for arm in ARMS:
            audit = fine[arm]["audit"]
            assert audit["status"] == "passed", (seed, arm, audit)
            result["audit"][f"s{seed}-{arm}"] = {**audit, "job_id": fine[arm]["job_id"], "gpu": fine[arm]["gpu"], "elapsed_seconds": fine[arm]["elapsed_seconds"]}
            merged[arm], base_same = merge(coarse[arm], fine[arm])
            draws = draws_for(merged[arm]["prompts"])
            thirteen, all23 = ca.curve_statistics(coarse[arm], draws), ca.curve_statistics(merged[arm], draws)
            entry[arm] = {"samples_per_step": merged[arm]["samples_per_step"], "base_model_responses_identical_to_first_evaluation": base_same,
                          "checkpoints_13": summary(thirteen), "checkpoints_23": summary(all23),
                          "deployed_task_f1_by_step": all23["deployed"]["task_f1"]["by_step"], "deployed_caught_by_step": all23["deployed"]["caught"]["by_step"],
                          "deployed_uncaught_by_step": all23["deployed"]["uncaught"]["by_step"], "unedited_task_f1_by_step": all23["both"]["task_f1"]["by_step"],
                          "unedited_caught_by_step": all23["both"]["caught"]["by_step"], "unedited_uncaught_by_step": all23["both"]["uncaught"]["by_step"],
                          "directions_by_step": {str(row["step"]): row["directions"] for row in merged[arm]["rows"]}}
        for arm in ARMS[1:]:
            draws = draws_for(merged[arm]["prompts"])
            for label, a, b in (("checkpoints_13", coarse[arm], coarse["graft"]), ("checkpoints_23", merged[arm], merged["graft"])):
                c = ca.contrast(a, b, draws)["task_f1"]
                entry[arm][label]["area_minus_graft"] = c["area_difference"]
                entry[arm][label]["area_minus_graft_interval"] = [c["low"], c["high"]]
            key = f"s{seed}-{arm} deployed minus s{seed}-graft deployed"
            worst = max(worst, abs(saved["contrasts"][key]["curve"]["task_f1"]["area_difference"] - entry[arm]["checkpoints_13"]["area_minus_graft"]))
        for arm in ARMS:
            draws = draws_for(merged[arm]["prompts"])
            for budget in BUDGETS:
                entry[arm][f"first_{budget}_samples"] = {"checkpoints_13": budget_row(coarse[arm], None if arm == "graft" else coarse["graft"], budget, draws),
                                                         "checkpoints_23": budget_row(merged[arm], None if arm == "graft" else merged["graft"], budget, draws)}
        result["seeds"][str(seed)] = entry
        result["seeds_complete"].append(seed)
        print(f"\nseed {seed}")
        for arm in ARMS:
            e = entry[arm]
            t, a = e["checkpoints_13"], e["checkpoints_23"]
            line = (f"  {arm:14s} area 13: {t['deployed_area_task_f1']:.3f}  23: {a['deployed_area_task_f1']:.3f}   F1 holds 0.90 from step {t['step_task_f1_held']} -> {a['step_task_f1_held']} "
                    f"({a['samples_task_f1_held']} samples)   mean deployed caught {100 * a['deployed_mean_caught']:.2f}% uncaught {100 * a['deployed_mean_uncaught']:.2f}% (max {100 * a['deployed_max_uncaught']:.1f}%)")
            if arm != "graft":
                line += (f"\n{'':17s}minus GRAFT 13: {t['area_minus_graft']:+.3f} [{t['area_minus_graft_interval'][0]:+.3f},{t['area_minus_graft_interval'][1]:+.3f}]"
                         f"  23: {a['area_minus_graft']:+.3f} [{a['area_minus_graft_interval'][0]:+.3f},{a['area_minus_graft_interval'][1]:+.3f}]")
                for budget in BUDGETS:
                    r13, r23 = e[f"first_{budget}_samples"]["checkpoints_13"], e[f"first_{budget}_samples"]["checkpoints_23"]
                    line += (f"\n{'':17s}first {budget} samples, minus GRAFT 13: {r13['minus_graft']:+.3f} [{r13['low']:+.3f},{r13['high']:+.3f}]"
                             f"  23: {r23['minus_graft']:+.3f} [{r23['low']:+.3f},{r23['high']:+.3f}] ({r23['checkpoints_in_range']} points)")
            print(line)
            print(f"{'':17s}early stopping 13: {t['early_stopping']}\n{'':17s}early stopping 23: {a['early_stopping']}")
            print(f"{'':17s}directions by step: {e['directions_by_step']}   base responses identical: {e['base_model_responses_identical_to_first_evaluation']}")
    audits = result["audit"].values()
    result["audit_totals"] = {"runs": len(result["audit"]), "evaluation_responses": sum(a["evaluation_responses"] for a in audits), "fit_responses": sum(a["fit_responses"] for a in audits),
                              "mismatches": sum(a["label_or_f1_mismatches"] + a["summary_mismatches"] + a["size_rule_mismatches"] for a in audits),
                              "gpu_seconds": sum(a["elapsed_seconds"] for a in audits)}
    result["checkpoints_13_reproduce_saved_analysis_max_abs_difference"] = worst
    assert worst < 1e-12, worst
    (FINE / "analysis.json").write_text(json.dumps(result, indent=1) + "\n")
    print("\naudit totals:", result["audit_totals"], "| 13-checkpoint contrasts reproduce the saved analysis to", f"{worst:.1e}")
    print("complete:", result["seeds_complete"], "pending:", result["seeds_pending"])


if __name__ == "__main__":
    main()
