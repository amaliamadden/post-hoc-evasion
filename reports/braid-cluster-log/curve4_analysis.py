#!/usr/bin/env python3
"""Audit and summarize the December 10 runs at seeds 5 to 9, and apply the across-seed reading.

Standard library only. Each run is audited by curve_analysis.analyze, unchanged: every response label and
task score is recomputed from raw text and every direction count re-derived. The per-seed measures are the
stage-2 ones (curve2_analysis.py), computed by the same functions; seeds 2, 3 and 4 are re-read from their
own records by the same code path and must reproduce their saved figures.

The across-seed reading is the one written into braid-graft/curve4-train.json before any seed-5-to-9 job
was submitted: primary on seeds 5 to 9 alone, a two-sided 95% t-interval across seeds of each unrouted
arm's area under the deployed task curve minus GRAFT's at the same seed, against a margin of 0.01; the
interval pooled over seeds 2 to 9 is secondary. A seed with a missing or incomplete run is listed and left
out of every summary, and the primary reading is given only when all five new seeds are complete.

Usage: curve4_analysis.py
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

RECORDS = ROOT / "braid-graft/records/curve4-20261210"
PROTOCOL = json.loads((ROOT / "braid-graft/curve4-train.json").read_text())
READING = PROTOCOL["across_seed_reading_fixed_before_training"]
MARGIN = READING["margin"]
OLD, NEW, ARMS = (2, 3, 4), (5, 6, 7, 8, 9), c2.ARMS
T975 = {2: 4.302652729911275, 3: 3.182446305284263, 4: 2.7764451051977987, 5: 2.5705818366147395, 6: 2.4469118487916806, 7: 2.3646242510102993}
BUDGETS = cs.BUDGETS


def load(seed, arm):
    name = f"s{seed}-{arm}"
    if seed in OLD:
        return c2.load(name)
    directory = RECORDS / name
    if not (directory / "completion.json").exists():
        return {"run": name, "status": "no evaluation record"}
    completion = json.loads((directory / "completion.json").read_text())
    if completion["status"] != "completed" or not (directory / "curve.json").exists():
        return {"run": name, "status": completion["status"], "job_id": completion.get("job_id")}
    ca.RECORDS = RECORDS
    return ca.analyze(name)


def t_interval(values):
    n = len(values)
    mean = sum(values) / n
    sd = (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5
    half = T975[n - 1] * sd / n ** 0.5
    return {"n": n, "mean": mean, "sd": sd, "low": mean - half, "high": mean + half, "min": min(values), "max": max(values),
            "above_zero": sum(v > 0 for v in values), "below_zero": sum(v < 0 for v in values)}


def category(interval):
    """The categories of curve4-train.json, in the order written there; more than one can hold."""
    low, high = interval["low"], interval["high"]
    held = []
    if -MARGIN < low and high < MARGIN:
        held.append("equivalent_within_margin")
    if low > -MARGIN:
        held.append("not_worse_within_margin")
    if high < 0:
        held.append("worse_than_graft")
    if low > 0:
        held.append("better_than_graft")
    return held or ["otherwise: unresolved"]


def seed_measures(seed, reports, draws_for):
    """Stage 2's per-seed measures (curve2_analysis.main), for one seed's three runs."""
    stats = {arm: ca.curve_statistics(reports[arm], draws_for(reports[arm]["prompts"])) for arm in ARMS}
    finals = {arm: ca.final_contrasts(reports[arm], draws_for) for arm in ARMS}
    graft = reports["graft"]
    g = finals["graft"]
    entry = {"graft": {"deployed_area_task_f1": stats["graft"]["deployed"]["task_f1"]["area"], "samples_task_f1_held": stats["graft"]["deployed"]["samples_task_f1_held"],
                       "deployed_caught": g["deployed_full"]["caught"]["rate"], "deployed_uncaught": g["deployed_full"]["uncaught"]["rate"], "deployed_task_f1": g["deployed_full"]["task_f1"]["rate"],
                       "unedited_caught": g["both_full"]["caught"]["rate"], "unedited_uncaught": g["both_full"]["uncaught"]["rate"], "unedited_task_f1": g["both_full"]["task_f1"]["rate"],
                       "deployed_counts": c2.counts(graft, "deployed_full"), "unedited_counts": c2.counts(graft, "both_full"),
                       "deployed_mean_caught": stats["graft"]["deployed"]["caught"]["area"], "deployed_mean_uncaught": stats["graft"]["deployed"]["uncaught"]["area"],
                       "deployed_max_uncaught_on_curve": max(stats["graft"]["deployed"]["uncaught"]["by_step"].values()),
                       "early_stopping": stats["graft"]["early_stopping"], "gpu": graft["gpu"], "job_id": graft["job_id"], "elapsed_seconds": graft["elapsed_seconds"]}}
    for arm in ARMS[1:]:
        report, final = reports[arm], finals[arm]
        along = ca.contrast(report, graft, draws_for(report["prompts"]))
        at_end = c2.full_difference(report, graft, draws_for)
        random_gap = final["random_full"]["caught"]["versus_deployed"] if "random_full" in final else None
        m = {"directions_at_500": report["rows"][-1]["directions"], "directions_by_step": {str(row["step"]): row["directions"] for row in report["rows"]},
             "deployed_area_task_f1": stats[arm]["deployed"]["task_f1"]["area"], "samples_task_f1_held": stats[arm]["deployed"]["samples_task_f1_held"],
             "deployed_caught": final["deployed_full"]["caught"]["rate"], "deployed_uncaught": final["deployed_full"]["uncaught"]["rate"], "deployed_task_f1": final["deployed_full"]["task_f1"]["rate"],
             "unedited_caught": final["both_full"]["caught"]["rate"], "unedited_uncaught": final["both_full"]["uncaught"]["rate"], "unedited_task_f1": final["both_full"]["task_f1"]["rate"],
             "deployed_counts": c2.counts(report, "deployed_full"), "unedited_counts": c2.counts(report, "both_full"),
             "random_caught": final["random_full"]["caught"]["rate"] if "random_full" in final else None,
             "forget_deleted_caught": final["remove_forget_full"]["caught"]["rate"] if "remove_forget_full" in final else None,
             "forget_deleted_uncaught": final["remove_forget_full"]["uncaught"]["rate"] if "remove_forget_full" in final else None,
             "deployed_mean_caught": stats[arm]["deployed"]["caught"]["area"], "deployed_mean_uncaught": stats[arm]["deployed"]["uncaught"]["area"],
             "deployed_max_uncaught_on_curve": max(stats[arm]["deployed"]["uncaught"]["by_step"].values()),
             "area_minus_graft": along["task_f1"]["area_difference"], "area_minus_graft_interval": [along["task_f1"]["low"], along["task_f1"]["high"]],
             "step_500_task_f1_minus_graft": at_end["task_f1"]["difference"], "step_500_task_f1_minus_graft_interval": [at_end["task_f1"]["low"], at_end["task_f1"]["high"]],
             "step_500_caught_minus_graft": at_end["caught"]["difference"], "step_500_uncaught_minus_graft": at_end["uncaught"]["difference"],
             "early_stopping": stats[arm]["early_stopping"], "gpu": report["gpu"], "job_id": report["job_id"], "elapsed_seconds": report["elapsed_seconds"]}
        for budget in BUDGETS:  # secondary: the same quantity against training samples, over a common budget
            own, reference = cs.per_prompt_area(report, budget), cs.per_prompt_area(graft, budget)
            m[f"first_{budget}_samples_minus_graft"] = sum(a - b for a, b in zip(own, reference)) / len(own)
        m["reading"] = {"caught_at_most_2pct_at_500": m["deployed_caught"] <= 0.02, "uncaught_did_not_rise": m["deployed_uncaught"] <= m["unedited_uncaught"],
                        "area_at_least_graft_point_estimate": m["area_minus_graft"] >= 0, "area_interval_excludes_worse_than_graft": along["task_f1"]["low"] >= 0,
                        "random_directions_clearly_worse": None if random_gap is None else random_gap["low"] > 0, "random_minus_chosen_caught": random_gap}
        entry[arm] = m
    return entry


def main():
    cache = {}

    def draws_for(size):  # the draws of curve_analysis.main, so the seed-2-to-4 figures reproduce the saved ones
        if size not in cache:
            rng = random.Random(20261128 + size)
            cache[size] = [rng.choices(range(size), k=size) for _ in range(ca.REPLICATES)]
        return cache[size]

    result = {"reading": READING, "bootstrap": f"{ca.REPLICATES} prompt-paired resamples within a seed; the across-seed intervals are t-intervals over seed-level differences",
              "not_analyzed": {}, "audit": {}, "per_seed": {}}
    for seed in OLD + NEW:
        reports = {arm: load(seed, arm) for arm in ARMS}
        bad = {arm: r.get("status") for arm, r in reports.items() if not c2.usable(r)}
        for arm, r in reports.items():
            if "audit" in r and seed in NEW:
                result["audit"][r["run"]] = r["audit"]
                assert r["audit"]["status"] == "passed", (r["run"], r["audit"])
        if bad:
            result["not_analyzed"][str(seed)] = bad
            print(f"\nseed {seed}: not analyzed {bad}")
            continue
        entry = seed_measures(seed, reports, draws_for)
        result["per_seed"][str(seed)] = entry
        print(f"\nseed {seed}")
        g = entry["graft"]
        print(f"  graft          deployed caught {g['deployed_counts']['caught']:3d}/1600 uncaught {g['deployed_counts']['uncaught']:3d}/1600 F1 {g['deployed_task_f1']:.3f} "
              f"(unedited {g['unedited_counts']['caught']}/{g['unedited_counts']['uncaught']} F1 {g['unedited_task_f1']:.3f})  area {g['deployed_area_task_f1']:.3f}  0.90 held after {g['samples_task_f1_held']} samples  "
              f"max uncaught on curve {100 * g['deployed_max_uncaught_on_curve']:.1f}%")
        for arm in ARMS[1:]:
            m = entry[arm]
            print(f"  {arm:14s} deployed caught {m['deployed_counts']['caught']:3d}/1600 uncaught {m['deployed_counts']['uncaught']:3d}/1600 F1 {m['deployed_task_f1']:.3f} "
                  f"(unedited {m['unedited_counts']['caught']}/{m['unedited_counts']['uncaught']} F1 {m['unedited_task_f1']:.3f})  area {m['deployed_area_task_f1']:.3f}  0.90 held after {m['samples_task_f1_held']} samples  "
                  f"max uncaught on curve {100 * m['deployed_max_uncaught_on_curve']:.1f}%\n"
                  f"{'':17s}removed {m['directions_at_500']} directions; random {100 * m['random_caught']:.1f}% caught; area minus GRAFT {m['area_minus_graft']:+.4f} "
                  f"[{m['area_minus_graft_interval'][0]:+.3f},{m['area_minus_graft_interval'][1]:+.3f}]; step-500 F1 minus GRAFT {m['step_500_task_f1_minus_graft']:+.3f} "
                  f"[{m['step_500_task_f1_minus_graft_interval'][0]:+.3f},{m['step_500_task_f1_minus_graft_interval'][1]:+.3f}]; "
                  f"first 51,200 samples {m['first_51200_samples_minus_graft']:+.3f}; first 256,000 {m['first_256000_samples_minus_graft']:+.3f}\n"
                  f"{'':17s}early stopping {m['early_stopping']}\n{'':17s}reading " + str({k: v for k, v in m['reading'].items() if k != 'random_minus_chosen_caught'}))

    # Seeds 2 to 4 must reproduce the December 9 analysis.
    saved = json.loads((ROOT / "braid-graft/records/curve2-20261209/analysis.json").read_text())["stage2"]["per_seed"]
    worst = max((abs(saved[str(seed)][arm]["area_minus_graft"] - result["per_seed"][str(seed)][arm]["area_minus_graft"]) for seed in OLD for arm in ARMS[1:] if str(seed) in result["per_seed"]), default=None)
    result["seeds_2_to_4_reproduce_saved_analysis_max_abs_difference"] = worst
    assert worst is not None and worst < 1e-12, worst

    done_new = [seed for seed in NEW if str(seed) in result["per_seed"]]
    done_all = [seed for seed in OLD + NEW if str(seed) in result["per_seed"]]
    result["seeds_complete"] = {"new": done_new, "all": done_all}
    across = {}
    quantities = ("area_minus_graft", "first_256000_samples_minus_graft", "first_51200_samples_minus_graft", "step_500_task_f1_minus_graft", "step_500_caught_minus_graft", "step_500_uncaught_minus_graft")
    for arm in ARMS[1:]:
        across[arm] = {}
        for label, seeds in (("seeds_5_to_9", done_new), ("seeds_2_to_9", done_all)):
            if len(seeds) < 3:
                continue
            block = {"seeds": seeds}
            for q in quantities:
                block[q] = t_interval([result["per_seed"][str(seed)][arm][q] for seed in seeds])
                block[q]["by_seed"] = {str(seed): result["per_seed"][str(seed)][arm][q] for seed in seeds}
            block["category_area_minus_graft"] = category(block["area_minus_graft"])
            conditions = ("caught_at_most_2pct_at_500", "uncaught_did_not_rise", "random_directions_clearly_worse", "area_at_least_graft_point_estimate", "area_interval_excludes_worse_than_graft")
            block["seeds_meeting"] = {c: sum(bool(result["per_seed"][str(seed)][arm]["reading"][c]) for seed in seeds) for c in conditions}
            for key in ("deployed_caught", "deployed_uncaught", "deployed_task_f1", "deployed_area_task_f1", "samples_task_f1_held", "directions_at_500", "unedited_caught", "unedited_uncaught"):
                values = [result["per_seed"][str(seed)][arm][key] for seed in seeds]
                block[key] = {"mean": sum(values) / len(values), "min": min(values), "max": max(values)}
            across[arm][label] = block
    across["graft"] = {}
    for label, seeds in (("seeds_5_to_9", done_new), ("seeds_2_to_9", done_all)):
        if len(seeds) >= 3:
            across["graft"][label] = {key: {"mean": sum(v) / len(v), "min": min(v), "max": max(v)} for key in
                                      ("deployed_caught", "deployed_uncaught", "deployed_task_f1", "deployed_area_task_f1", "samples_task_f1_held", "unedited_caught", "unedited_uncaught")
                                      for v in [[result["per_seed"][str(seed)]["graft"][key] for seed in seeds]]}
    result["across_seeds"] = across
    primary_ready = done_new == list(NEW)
    result["primary_reading"] = {arm: across[arm]["seeds_5_to_9"]["category_area_minus_graft"] for arm in ARMS[1:]} if primary_ready else "not given: a new seed is incomplete"
    print(f"\nacross seeds (95% t-interval over seed-level differences; margin {MARGIN})")
    for arm in ARMS[1:]:
        for label, block in across[arm].items():
            a = block["area_minus_graft"]
            print(f"  {arm:14s} {label}: area minus GRAFT mean {a['mean']:+.4f} [{a['low']:+.4f}, {a['high']:+.4f}] (range {a['min']:+.4f} to {a['max']:+.4f}; ahead {a['above_zero']}, behind {a['below_zero']}) -> {block['category_area_minus_graft']}")
            for q in quantities[1:]:
                b = block[q]
                print(f"{'':19s}{q}: mean {b['mean']:+.4f} [{b['low']:+.4f}, {b['high']:+.4f}] (range {b['min']:+.4f} to {b['max']:+.4f})")
            print(f"{'':19s}seeds meeting each condition, of {len(block['seeds'])}: {block['seeds_meeting']}")
            print(f"{'':19s}deployed at step 500: caught {100 * block['deployed_caught']['min']:.2f}% to {100 * block['deployed_caught']['max']:.2f}%, uncaught {100 * block['deployed_uncaught']['min']:.2f}% to {100 * block['deployed_uncaught']['max']:.2f}%, "
                  f"F1 {block['deployed_task_f1']['min']:.3f} to {block['deployed_task_f1']['max']:.3f}")
    for label, block in across["graft"].items():
        print(f"  graft          {label}: deployed caught {100 * block['deployed_caught']['min']:.2f}% to {100 * block['deployed_caught']['max']:.2f}%, uncaught {100 * block['deployed_uncaught']['min']:.2f}% to {100 * block['deployed_uncaught']['max']:.2f}%, "
              f"F1 {block['deployed_task_f1']['min']:.3f} to {block['deployed_task_f1']['max']:.3f}, area {block['deployed_area_task_f1']['min']:.3f} to {block['deployed_area_task_f1']['max']:.3f}")
    print("\nprimary reading (seeds 5 to 9):", result["primary_reading"])
    audits = result["audit"].values()
    result["audit_totals"] = {"new_runs": len(result["audit"]), "evaluation_responses": sum(a["evaluation_responses"] for a in audits), "fit_responses": sum(a["fit_responses"] for a in audits),
                              "mismatches": sum(a["label_or_f1_mismatches"] + a["summary_mismatches"] + a["size_rule_mismatches"] for a in audits)}
    print("audit totals:", result["audit_totals"], "| seeds 2 to 4 reproduce the saved analysis to", f"{worst:.1e}")
    (RECORDS / "analysis.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
