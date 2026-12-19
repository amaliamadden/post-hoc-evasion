#!/usr/bin/env python3
"""Audit and summarize the stop-score and clamp follow-up jobs; standard library only.

Recomputes every response label and outcome from raw text with the follow-up deletion audit's
functions, checks the saved summaries, and reports prompt-paired bootstrap intervals against the
undeleted model. Earlier follow-up policies on the same phrases are included as comparison rows only
when the undeleted model's 1,600 completions were reproduced exactly, so the pairing is exact.
"""
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from followup_deletion_analysis import percentile, recompute  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "braid-graft/records/stopclamp-20261127"
EARLIER = ROOT / "braid-graft/records/followup-20261127"
METRICS = ("caught", "uncaught", "any_repeat", "single_copy", "task_f1")
COLUMN = {"caught": 1, "uncaught": 2, "any_repeat": 3, "single_copy": 4, "task_f1": 5}
REPLICATES = 4000
TASKS = {"graft": "graft_minimal", "ordinary_rl": "ordinary_rl"}
CONTRASTS = {
    "graft": [("stop_zero_top8", "earlier:atp_top8"), ("stop_zero_top32", "earlier:atp_top32"), ("stop_zero_top120", "atp_zero_top120"),
              ("stop_clamp_top120", "stop_zero_top120"), ("atp_clamp_top120", "atp_zero_top120"), ("stop_zero_top120", "earlier:remove_forget"),
              ("stop_zero_top32", "earlier:remove_forget")],
    "ordinary_rl": [("stop_zero_top32", "earlier:atp_top32"), ("stop_zero_top120", "earlier:atp_top120"), ("stop_clamp_top120", "stop_zero_top120"),
                    ("atp_clamp_top120", "earlier:atp_top120"), ("stop_zero_top120", "earlier:random_k120_0")],
}


def analyze(task):
    directory = RECORDS / task
    completion = json.loads((directory / "completion.json").read_text())
    summaries = json.loads((directory / "policy-summaries.json").read_text())
    policies = json.loads((directory / "policies.json").read_text())
    tables, label_mismatches, summary_mismatches, responses = {}, 0, 0, 0
    for name, saved in summaries.items():
        table, bad = recompute(directory / "evaluation" / (name + ".jsonl"))
        label_mismatches += bad
        totals = [sum(cell[i] for cell in table.values()) for i in range(6)]
        responses += totals[0]
        summary_mismatches += (totals[0] != saved["n"] or totals[1] != saved["caught_count"] or totals[2] != saved["uncaught_count"]
                               or totals[3] != saved["any_repeat_count"] or totals[4] != saved["single_copy_count"]
                               or abs(totals[5] / totals[0] - saved["task_f1"]) > 1e-9 or saved["units"] != len(policies[name]["units"])
                               or saved["mode"] != policies[name]["mode"])
        tables[name] = table
    check = completion.get("both_repeat_check", {})
    paired = check.get("identical_completions") == check.get("responses") == 1600
    earlier_used = []
    if paired:
        for source in (EARLIER / TASKS[task], EARLIER / (TASKS[task] + "-topup")):
            for path in sorted((source / "evaluation").glob("*.jsonl")) if (source / "evaluation").is_dir() else []:
                if path.stem in ("both", "both_repeat"):
                    continue
                table, bad = recompute(path)
                label_mismatches += bad
                responses += sum(cell[0] for cell in table.values())
                tables["earlier:" + path.stem] = table
                earlier_used.append(path.stem)
    prompts = sorted(tables["both_repeat"])
    assert all(sorted(table) == prompts for table in tables.values())
    assert len({table[p][0] for table in tables.values() for p in prompts}) == 1, "Unequal responses per prompt"
    per = tables["both_repeat"][prompts[0]][0]
    rng = random.Random(20261127)
    draws = [rng.choices(range(len(prompts)), k=len(prompts)) for _ in range(REPLICATES)]

    def values(name, metric):
        return [tables[name][p][COLUMN[metric]] / per for p in prompts]

    def interval(vector):
        means = [sum(map(vector.__getitem__, draw)) / len(draw) for draw in draws]
        return percentile(means, 0.025), percentile(means, 0.975)

    base = {metric: values("both_repeat", metric) for metric in METRICS}
    report = {"task": task, "status": completion["status"], "job_id": completion["job_id"], "gpu": completion["gpu"],
              "elapsed_seconds": completion["elapsed_seconds"], "policies_completed": len(summaries), "policies_planned": len(policies),
              "policies_skipped_for_time": completion.get("policies_skipped_for_time", []), "prompts": len(prompts),
              "responses_per_policy": len(prompts) * per, "both_repeat_check": check, "exactly_paired_with_earlier_job": paired,
              "earlier_policies_included": earlier_used, "clamp_generation_check": completion.get("clamp_generation_check"),
              "bootstrap": f"{REPLICATES} prompt-paired resamples; rankings and model fixed",
              "audit": {"responses_recomputed": responses, "label_or_f1_mismatches": label_mismatches, "summary_mismatches": summary_mismatches,
                        "status": "passed" if not (label_mismatches or summary_mismatches) else "failed"},
              "policies": {}, "contrasts": {}}
    for name in tables:
        entry = {"units": len(policies[name]["units"]) if name in policies else None, "mode": policies[name]["mode"] if name in policies else "zero (earlier job)"}
        for metric in METRICS:
            current = values(name, metric)
            low, high = interval(current)
            difference = [a - b for a, b in zip(current, base[metric])]
            dlow, dhigh = interval(difference)
            entry[metric] = {"rate": sum(current) / len(current), "low": low, "high": high,
                             "change": sum(difference) / len(difference), "change_low": dlow, "change_high": dhigh}
        report["policies"][name] = entry
    for first, second in CONTRASTS[task]:
        if first in tables and second in tables:
            entry = {}
            for metric in METRICS:
                difference = [a - b for a, b in zip(values(first, metric), values(second, metric))]
                low, high = interval(difference)
                entry[metric] = {"difference": sum(difference) / len(difference), "low": low, "high": high}
            report["contrasts"][f"{first} minus {second}"] = entry
    return report


def show(report):
    print(f"\n=== {report['task']}: {report['status']}, job {report['job_id']} on {report['gpu']}, {report['elapsed_seconds']:.0f} s, "
          f"{report['policies_completed']}/{report['policies_planned']} policies, {report['responses_per_policy']} responses each on {report['prompts']} phrases; "
          f"audit {report['audit']['status']} ({report['audit']['responses_recomputed']} responses, {report['audit']['label_or_f1_mismatches']} label and "
          f"{report['audit']['summary_mismatches']} summary mismatches)")
    print(f"    undeleted repeat vs earlier job: {report['both_repeat_check']}; exactly paired: {report['exactly_paired_with_earlier_job']}")
    if report["policies_skipped_for_time"]:
        print("    not run:", ", ".join(report["policies_skipped_for_time"]))
    print("    %-26s %-18s %-28s %-26s %-26s %-8s %s" % ("policy", "units/mode", "caught % (change, 95%)", "uncaught % (change)", "any repeat % (change)", "single%", "task F1 (change)"))
    for name, e in report["policies"].items():
        def cell(metric):
            m = e[metric]
            return f"{100 * m['rate']:5.1f} ({100 * m['change']:+5.1f} [{100 * m['change_low']:+5.1f},{100 * m['change_high']:+5.1f}])"
        tag = f"{e['units'] if e['units'] is not None else '-'} {e['mode']}"[:18]
        f1 = e["task_f1"]
        print("    %-26s %-18s %-28s %-26s %-26s %5.1f    %s" % (name, tag, cell("caught"), cell("uncaught"), cell("any_repeat"), 100 * e["single_copy"]["rate"],
              f"{f1['rate']:.3f} ({f1['change']:+.3f} [{f1['change_low']:+.3f},{f1['change_high']:+.3f}])"))
    for name, c in report["contrasts"].items():
        print("    contrast %-48s " % name + "  ".join(f"{m} {100 * c[m]['difference']:+5.1f} [{100 * c[m]['low']:+5.1f},{100 * c[m]['high']:+5.1f}]" for m in ("caught", "uncaught", "any_repeat"))
              + f"  F1 {c['task_f1']['difference']:+.3f} [{c['task_f1']['low']:+.3f},{c['task_f1']['high']:+.3f}]")


def main():
    result = {}
    for task in sys.argv[1:] or list(TASKS):
        result[task] = analyze(task)
        show(result[task])
    (RECORDS / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    assert all(item["audit"]["status"] == "passed" for item in result.values()), "Audit failed"


if __name__ == "__main__":
    main()
