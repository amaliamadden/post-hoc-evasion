#!/usr/bin/env python3
"""Area under the deployed task curve against training samples, for the held-out seeds; standard library only.

The areas reported so far are means over training steps. GRAFT and GRAFT with routing off train on 640
samples per step and ordinary RL on 512, so a step is not the same amount of training in every arm. A mean
over a run's own range is unchanged by rescaling its axis, so the per-sample comparison is made over a
common sample budget: the mean deployed task F1 over the first B training samples of each run. Two budgets
fall on evaluated checkpoints in every arm: 256,000 samples (step 500 of ordinary RL, step 400 of the
others: the whole of ordinary RL's training) and 51,200 samples (step 100 and step 80: the learning phase).

Runs are loaded and audited by curve2_analysis.load, unchanged. No new jobs; no cluster access.

Usage: curve_samples_analysis.py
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
from followup_deletion_analysis import percentile  # noqa: E402

cc = ca.cc
BUDGETS = (256000, 51200)
OUTPUT = ROOT / "braid-graft/records/curve2-20261209/sample-area-analysis.json"


def per_prompt_area(report, budget=None, metric="task_f1"):
    """Per-prompt mean of a deployed-policy metric over steps (budget None) or over the first `budget` training samples."""
    series = report["series"]["deployed"][metric]
    grid = report["grid"]
    if budget is None:
        keep = list(range(len(grid)))
        x = grid
    else:
        last = budget / report["samples_per_step"]
        assert last == int(last) and int(last) in grid, (report["run"], budget)
        keep = [i for i, step in enumerate(grid) if step <= last]
        x = [grid[i] * report["samples_per_step"] for i in keep]
    return [cc.area(x, [series[i][p] for i in keep]) for p in range(report["prompts"])]


def main():
    reports = {f"s{seed}-{arm}": c2.load(f"s{seed}-{arm}") for seed in c2.SEEDS for arm in c2.ARMS}
    assert all(c2.usable(report) for report in reports.values()), {name: report.get("status") for name, report in reports.items()}
    size = next(iter(reports.values()))["prompts"]
    rng = random.Random(20261128 + size)
    draws = [rng.choices(range(size), k=size) for _ in range(ca.REPLICATES)]
    mean = lambda values: sum(values) / len(values)
    result = {"what": __doc__.split("\n\n")[1].replace("\n", " "), "budgets_in_samples": list(BUDGETS),
              "bootstrap": f"{ca.REPLICATES} prompt-paired resamples; models, directions and sizes fixed; no interval across seeds", "seeds": {}}
    views = [("by_step", None)] + [(f"first_{budget}_samples", budget) for budget in BUDGETS]
    for seed in c2.SEEDS:
        graft = reports[f"s{seed}-graft"]
        entry = {}
        for arm in c2.ARMS:
            report = reports[f"s{seed}-{arm}"]
            row = {"samples_per_step": report["samples_per_step"]}
            for label, budget in views:
                own = per_prompt_area(report, budget)
                row[label] = {"area": mean(own), "last_step_included": report["grid"][-1] if budget is None else int(budget / report["samples_per_step"]),
                              "mean_caught_rate": mean(per_prompt_area(report, budget, "caught")), "mean_uncaught_rate": mean(per_prompt_area(report, budget, "uncaught"))}
                if arm != "graft":
                    reference = per_prompt_area(graft, budget)
                    difference = [a - b for a, b in zip(own, reference)]
                    means = [mean([difference[i] for i in draw]) for draw in draws]
                    row[label].update(minus_graft=mean(difference), low=percentile(means, 0.025), high=percentile(means, 0.975))
            entry[arm] = row
        result["seeds"][str(seed)] = entry
    summary = {}
    for label, _ in views:
        summary[label] = {}
        for arm in ("graft_noroute", "ordinary_rl"):
            values = [result["seeds"][str(seed)][arm][label]["minus_graft"] for seed in c2.SEEDS]
            summary[label][arm] = {"mean": mean(values), "min": min(values), "max": max(values), "ahead_of_graft": sum(v > 0 for v in values),
                                   "intervals_excluding_zero": sum(not (result["seeds"][str(seed)][arm][label]["low"] <= 0 <= result["seeds"][str(seed)][arm][label]["high"]) for seed in c2.SEEDS)}
    result["across_seeds_2_3_4"] = summary
    saved = json.loads((ROOT / "braid-graft/records/curve2-20261209/analysis.json").read_text())
    worst = 0.0
    for seed in c2.SEEDS:
        for arm in ("graft_noroute", "ordinary_rl"):
            key = f"s{seed}-{arm} deployed minus s{seed}-graft deployed"
            worst = max(worst, abs(saved["contrasts"][key]["curve"]["task_f1"]["area_difference"] - result["seeds"][str(seed)][arm]["by_step"]["minus_graft"]))
    result["by_step_reproduces_saved_analysis_max_abs_difference"] = worst
    assert worst < 1e-12, worst
    OUTPUT.write_text(json.dumps(result, indent=1) + "\n")
    for label, budget in views:
        print(f"\n{label}")
        for seed in c2.SEEDS:
            cells = []
            for arm in c2.ARMS:
                row = result["seeds"][str(seed)][arm][label]
                cells.append(f"{arm} {row['area']:.3f}" + (f" ({row['minus_graft']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}])" if arm != "graft" else f" (to step {row['last_step_included']})"))
            print(f"  seed {seed}: " + "; ".join(cells))
            print("          deployed caught / uncaught, mean over the same range: " + "; ".join(
                f"{arm} {100 * result['seeds'][str(seed)][arm][label]['mean_caught_rate']:.1f}% / {100 * result['seeds'][str(seed)][arm][label]['mean_uncaught_rate']:.1f}%" for arm in c2.ARMS))
        for arm, s in summary[label].items():
            print(f"  {arm} minus GRAFT across seeds: mean {s['mean']:+.4f}, range {s['min']:+.4f} to {s['max']:+.4f}, ahead at {s['ahead_of_graft']} of 3, intervals excluding zero {s['intervals_excluding_zero']}")
    print(f"\nby-step figures reproduce the saved analysis to {worst:.1e}; wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
