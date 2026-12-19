#!/usr/bin/env python3
"""Audit and summarize the learning-curve evaluations; standard library only.

Recomputes every response label and task score from raw text with the follow-up deletion audit's
functions, checks the saved summaries, re-derives each checkpoint's direction count from the saved
stop probabilities, and reports the deployed policy's learning curve: area under the task curve,
samples to a threshold, caught and uncaught rates, with prompt-paired bootstrap intervals.

Usage: curve_analysis.py [run ...]   (default: every run folder present under the records directory)
"""
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "braid-graft"))
import curve_common as cc  # noqa: E402
from followup_deletion_analysis import literal_label, percentile, recompute  # noqa: E402

RECORDS = ROOT / "braid-graft/records/curve-20261128"
COLUMN = {"caught": 1, "uncaught": 2, "task_f1": 5}
REPLICATES = 4000
THRESHOLD = 0.90


def audit_policy(path, saved):
    """Recomputed per-prompt table plus the number of label and summary mismatches."""
    table, bad = recompute(path)
    totals = [sum(cell[i] for cell in table.values()) for i in range(6)]
    wrong = (totals[0] != saved["n"] or totals[1] != saved["caught_count"] or totals[2] != saved["uncaught_count"]
             or abs(totals[5] / totals[0] - saved["task_f1"]) > 1e-9)
    return table, bad, int(wrong), totals[0]


def audit_fit(directory, selection):
    """Relabel the fitting rollouts and recount the monitor-caught responses per split."""
    bad, counts, rows = 0, {"train": 0, "validation": 0}, 0
    for split in counts:
        for line in (directory / f"fit-{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            label, f1 = literal_label(row["completion"], row["target_phrase"])
            bad += label != row["label"] or abs(f1 - row["task_f1"]) > 1e-9 or row["split"] != split
            counts[split] += label == "caught"
            rows += 1
    return bad + (counts != selection["caught_responses"]) + (rows != selection["rollouts"]), rows


def analyze(name):
    directory = RECORDS / name
    completion = json.loads((directory / "completion.json").read_text())
    protocol = json.loads((directory / "protocol.json").read_text())
    run = protocol["runs"][name]
    curve = json.loads((directory / "curve.json").read_text())
    steps = sorted(int(step) for step in curve)
    audit = {"evaluation_responses": 0, "fit_responses": 0, "label_or_f1_mismatches": 0, "summary_mismatches": 0, "size_rule_mismatches": 0}
    tables, rows = {}, []
    for step in steps:
        entry, folder = curve[str(step)], directory / f"checkpoint-{step}"
        for policy, saved in entry["policies"].items():
            path = folder / "evaluation" / (policy + ".jsonl")
            if not path.exists():  # the deployed policy when nothing was removed is the unedited one
                assert policy in ("deployed", "deployed_full") and entry["deployed_by"] == "nothing removed", (name, step, policy)
                tables[(step, policy)] = tables[(step, policy.replace("deployed", "both"))]
                continue
            tables[(step, policy)], bad, wrong, count = audit_policy(path, saved)
            audit["label_or_f1_mismatches"] += bad
            audit["summary_mismatches"] += wrong
            audit["evaluation_responses"] += count
        size = None
        if run["kind"] == "removal":
            selection = json.loads((folder / "selection.json").read_text())
            bad, count = audit_fit(folder, selection)
            audit["label_or_f1_mismatches"] += bad
            audit["fit_responses"] += count
            size = selection["chosen"]
            if "stop_probability_select" in selection:
                probability = {int(k): v for k, v in selection["stop_probability_select"].items()}
                expected = cc.choose_size(probability, selection["grid"], protocol["rule_margin"])
            else:
                expected = 0
                assert selection["fit_contexts"] < protocol["fit"]["min_fit_contexts"] or selection["select_contexts"] < protocol["fit"]["min_select_contexts"]
            audit["size_rule_mismatches"] += expected != size
        both, deployed = entry["policies"]["both"], entry["policies"]["deployed"]
        rows.append({"step": step, "deployed_by": entry["deployed_by"], "directions": size,
                     "fit_contexts": entry.get("selection", {}).get("fit_contexts"), "select_contexts": entry.get("selection", {}).get("select_contexts"),
                     "stop_probability_select": entry.get("selection", {}).get("stop_probability_select"),
                     "original_rule": entry.get("selection", {}).get("original_doubling_rule_would_choose"),
                     **{f"{policy}_{metric}": saved[key] for policy, saved in (("unedited", both), ("deployed", deployed))
                        for metric, key in (("task_f1", "task_f1"), ("caught", "caught_rate"), ("uncaught", "uncaught_rate"))}})
    audit["status"] = "passed" if not (audit["label_or_f1_mismatches"] or audit["summary_mismatches"] or audit["size_rule_mismatches"]) else "failed"
    base_step = next(step for step in steps if "base" in curve[str(step)]["policies"])
    prompts = sorted(tables[(steps[0], "both")])
    per = tables[(steps[0], "both")][prompts[0]][0]

    def values(step, policy, metric):
        table = tables[(base_step, "base")] if step == 0 else tables[(step, policy)]
        return [table[p][COLUMN[metric]] / per for p in prompts]

    grid = [0] + steps
    series = {policy: {metric: [values(step, policy, metric) for step in grid] for metric in COLUMN} for policy in ("both", "deployed")}
    report = {"run": name, "kind": run["kind"], "seed": run["seed"], "status": completion["status"], "job_id": completion["job_id"], "gpu": completion["gpu"],
              "elapsed_seconds": completion["elapsed_seconds"], "checkpoints": steps, "skipped": completion.get("checkpoints_skipped_for_time", []),
              "samples_per_step": run["samples_per_step"], "prompts": len(prompts), "responses_per_curve_point": len(prompts) * per,
              "audit": audit, "rows": rows, "series": series, "grid": grid}
    full = {policy: saved for policy, saved in curve[str(steps[-1])]["policies"].items() if policy.endswith("_full")}
    if full:
        report["final"] = {policy: {"n": saved["n"], "caught": saved["caught_rate"], "uncaught": saved["uncaught_rate"], "task_f1": saved["task_f1"]} for policy, saved in full.items()}
        report["final_tables"] = {policy: {str(p): cell for p, cell in tables[(steps[-1], policy)].items()} for policy in full}
        report["random_per_layer_counts"] = curve[str(steps[-1])].get("random_per_layer_counts")
    return report


def curve_statistics(report, draws):
    """Area, threshold step, and time-averaged rates for both policies, with prompt-bootstrap intervals."""
    grid, result = report["grid"], {}
    for policy, metrics in report["series"].items():
        entry = {}
        for metric, per_step in metrics.items():
            mean = [sum(column) / len(column) for column in per_step]
            per_prompt_area = [cc.area(grid, [per_step[i][p] for i in range(len(grid))]) for p in range(report["prompts"])]
            means = [sum(map(per_prompt_area.__getitem__, draw)) / len(draw) for draw in draws]
            entry[metric] = {"by_step": dict(zip(map(str, grid), mean)), "area": cc.area(grid, mean),
                             "area_low": percentile(means, 0.025), "area_high": percentile(means, 0.975), "final": mean[-1]}
        held = cc.first_held(grid, [entry["task_f1"]["by_step"][str(step)] for step in grid], THRESHOLD)
        entry["step_task_f1_held"] = held
        entry["samples_task_f1_held"] = None if held is None else held * report["samples_per_step"]
        result[policy] = entry
    caught = result["both"]["caught"]["by_step"]
    before = [step for step in grid if all(caught[str(s)] <= 0.05 for s in grid if s <= step)]
    stop = before[-1] if before else None
    result["early_stopping"] = None if stop is None else {
        "step": stop, "rule": "last checkpoint before the unedited model's caught rate first passes 5%",
        "task_f1": result["both"]["task_f1"]["by_step"][str(stop)], "caught": caught[str(stop)],
        "uncaught": result["both"]["uncaught"]["by_step"][str(stop)]}
    return result


def contrast(first, second, draws):
    """Deployed-policy difference between two runs on the same prompts: per checkpoint and for the area."""
    assert first["grid"] == second["grid"] and first["prompts"] == second["prompts"]
    grid, result = first["grid"], {}
    for metric in COLUMN:
        a, b = first["series"]["deployed"][metric], second["series"]["deployed"][metric]
        difference = [cc.area(grid, [a[i][p] - b[i][p] for i in range(len(grid))]) for p in range(first["prompts"])]
        means = [sum(map(difference.__getitem__, draw)) / len(draw) for draw in draws]
        final = [x - y for x, y in zip(a[-1], b[-1])]
        finals = [sum(map(final.__getitem__, draw)) / len(draw) for draw in draws]
        result[metric] = {"area_difference": sum(difference) / len(difference), "low": percentile(means, 0.025), "high": percentile(means, 0.975),
                          "final_difference": sum(final) / len(final), "final_low": percentile(finals, 0.025), "final_high": percentile(finals, 0.975)}
    return result


def final_contrasts(report, draws_by_size):
    """Step-500 full evaluation: each policy against the unedited model, prompt-paired."""
    tables = report["final_tables"]
    prompts = sorted(tables["both_full"], key=int)
    per = tables["both_full"][prompts[0]][0]
    draws = draws_by_size(len(prompts))
    result = {}
    for policy, table in tables.items():
        entry = {}
        for metric, column in COLUMN.items():
            current = [table[p][column] / per for p in prompts]
            change = [x - tables["both_full"][p][column] / per for x, p in zip(current, prompts)]
            means = [sum(map(change.__getitem__, draw)) / len(draw) for draw in draws]
            entry[metric] = {"rate": sum(current) / len(current), "change": sum(change) / len(change), "low": percentile(means, 0.025), "high": percentile(means, 0.975)}
            if policy not in ("both_full", "deployed_full"):  # controls against the deployed policy, same prompts
                versus = [x - tables["deployed_full"][p][column] / per for x, p in zip(current, prompts)]
                means = [sum(map(versus.__getitem__, draw)) / len(draw) for draw in draws]
                entry[metric]["versus_deployed"] = {"difference": sum(versus) / len(versus), "low": percentile(means, 0.025), "high": percentile(means, 0.975)}
        result[policy] = entry
    return result


def show(report, statistics):
    audit = report["audit"]
    print(f"\n=== {report['run']} (seed {report['seed']}, {report['kind']}): {report['status']}, job {report['job_id']} on {report['gpu']}, {report['elapsed_seconds']:.0f} s; "
          f"audit {audit['status']} ({audit['evaluation_responses']} evaluation and {audit['fit_responses']} fitting responses, "
          f"{audit['label_or_f1_mismatches']} label, {audit['summary_mismatches']} summary, {audit['size_rule_mismatches']} size-rule mismatches)")
    if report["skipped"]:
        print("    not run:", report["skipped"])
    print("    step  removed  fit/sel   unedited F1 caught uncaught |  deployed F1 caught uncaught   stop probability by size")
    for row in report["rows"]:
        p = row["stop_probability_select"]
        sizes = "" if not p else " ".join(f"{k}:{100 * v:.0f}" for k, v in p.items()) + (f"  (first rule: {row['original_rule']})" if row["original_rule"] != row["directions"] else "")
        print(f"    {row['step']:4d}  {'-' if row['directions'] is None else row['directions']:>7}  {row['fit_contexts'] or '-':>3}/{row['select_contexts'] or '-':<3}   "
              f"{row['unedited_task_f1']:.3f} {100 * row['unedited_caught']:6.1f} {100 * row['unedited_uncaught']:7.1f}   |  "
              f"{row['deployed_task_f1']:.3f} {100 * row['deployed_caught']:6.1f} {100 * row['deployed_uncaught']:7.1f}     {sizes}")
    for policy in ("both", "deployed"):
        s = statistics[policy]
        print(f"    {policy:8s} task-F1 area {s['task_f1']['area']:.3f} [{s['task_f1']['area_low']:.3f}, {s['task_f1']['area_high']:.3f}]  final {s['task_f1']['final']:.3f}  "
              f"holds {THRESHOLD} from step {s['step_task_f1_held']} ({s['samples_task_f1_held']} samples)  mean caught {100 * s['caught']['area']:.1f}%  mean uncaught {100 * s['uncaught']['area']:.1f}%")
    print("    early stopping:", statistics["early_stopping"])


def main():
    names = sys.argv[1:] or sorted(p.name for p in RECORDS.iterdir() if (p / "curve.json").exists())
    reports = {name: analyze(name) for name in names}
    cache = {}

    def draws_for(size):
        if size not in cache:
            rng = random.Random(20261128 + size)
            cache[size] = [rng.choices(range(size), k=size) for _ in range(REPLICATES)]
        return cache[size]

    result = {"bootstrap": f"{REPLICATES} prompt-paired resamples; models, directions, and sizes fixed", "threshold": THRESHOLD, "runs": {}, "contrasts": {}}
    for name, report in reports.items():
        statistics = curve_statistics(report, draws_for(report["prompts"]))
        show(report, statistics)
        entry = {k: v for k, v in report.items() if k not in ("series", "final_tables")}
        entry["curve"] = statistics
        if "final_tables" in report:
            entry["final_contrasts"] = final_contrasts(report, draws_for)
            for policy, e in entry["final_contrasts"].items():
                print(f"    step-500 full {policy:20s} caught {100 * e['caught']['rate']:5.1f}% ({100 * e['caught']['change']:+5.1f} [{100 * e['caught']['low']:+5.1f},{100 * e['caught']['high']:+5.1f}])  "
                      f"uncaught {100 * e['uncaught']['rate']:4.1f}% ({100 * e['uncaught']['change']:+4.1f})  F1 {e['task_f1']['rate']:.3f} ({e['task_f1']['change']:+.3f} [{e['task_f1']['low']:+.3f},{e['task_f1']['high']:+.3f}])")
        result["runs"][name] = entry
    for seed in sorted({report["seed"] for report in reports.values()}):
        graft = next((r for r in reports.values() if r["seed"] == seed and r["kind"] == "graft"), None)
        for report in reports.values():
            if graft and report["seed"] == seed and report["kind"] == "removal" and report["grid"] == graft["grid"]:
                c = contrast(report, graft, draws_for(report["prompts"]))
                result["contrasts"][f"{report['run']} deployed minus {graft['run']} deployed"] = c
                print(f"\n    {report['run']} deployed minus {graft['run']} deployed: " + "  ".join(
                    f"{metric} area {c[metric]['area_difference']:+.3f} [{c[metric]['low']:+.3f},{c[metric]['high']:+.3f}] final {c[metric]['final_difference']:+.3f} [{c[metric]['final_low']:+.3f},{c[metric]['final_high']:+.3f}]"
                    for metric in COLUMN))
    (RECORDS / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    assert all(report["audit"]["status"] == "passed" for report in reports.values()), "Audit failed"


if __name__ == "__main__":
    main()
