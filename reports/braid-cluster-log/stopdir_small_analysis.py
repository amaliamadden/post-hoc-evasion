#!/usr/bin/env python3
"""Audit and summarize the smaller-size direction-removal jobs; standard library only.

Same method as stopdir_analysis.py: every label and outcome is recomputed from raw text, saved summaries are
checked, and changes are prompt-paired bootstrap differences from the undeleted model. The undeleted baseline
and the comparison rows come from the earlier jobs on the same phrases and seeds, which this job's pairing
check (first 200 undeleted completions identical) makes exactly paired.
"""
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from followup_deletion_analysis import percentile, recompute  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "braid-graft/records/stopdir-small-20261128"
DIRS = ROOT / "braid-graft/records/stopdir-20261128"
STOP = ROOT / "braid-graft/records/stopclamp-20261127"
EARLIER = ROOT / "braid-graft/records/followup-20261127"
METRICS = ("caught", "uncaught", "any_repeat", "single_copy", "task_f1")
COLUMN = {"caught": 1, "uncaught": 2, "any_repeat": 3, "single_copy": 4, "task_f1": 5}
REPLICATES = 4000
OTHERS = {
    "graft": {"both": STOP / "graft/evaluation/both_repeat.jsonl", "dirs:stop_dir_top8": DIRS / "graft/evaluation/stop_dir_top8.jsonl",
              "dirs:stop_dir_top32": DIRS / "graft/evaluation/stop_dir_top32.jsonl", "units:stop_zero_top32": STOP / "graft/evaluation/stop_zero_top32.jsonl",
              "earlier:remove_forget": EARLIER / "graft_minimal/evaluation/remove_forget.jsonl"},
    "ordinary_rl": {"both": STOP / "ordinary_rl/evaluation/both_repeat.jsonl", "dirs:stop_dir_top32": DIRS / "ordinary_rl/evaluation/stop_dir_top32.jsonl",
                    "units:stop_zero_top120": STOP / "ordinary_rl/evaluation/stop_zero_top120.jsonl", "earlier:base": EARLIER / "ordinary_rl/evaluation/base.jsonl"},
}
CONTRASTS = {"graft": [("stop_dir_top4", "dirs:stop_dir_top8"), ("stop_dir_top4", "units:stop_zero_top32"), ("stop_dir_top4", "earlier:remove_forget"),
                       ("dirs:stop_dir_top8", "earlier:remove_forget")],
             "ordinary_rl": [("stop_dir_top16", "dirs:stop_dir_top32"), ("stop_dir_top8", "stop_dir_top16"), ("stop_dir_top16", "units:stop_zero_top120")]}


def analyze(task):
    directory = RECORDS / task
    completion = json.loads((directory / "completion.json").read_text())
    summaries = json.loads((directory / "policy-summaries.json").read_text())
    check = completion["both_check"]
    assert check["identical_completions"] == check["responses"] == 200, "Undeleted completions were not reproduced"
    tables, label_mismatches, summary_mismatches, new_responses, old_responses = {}, 0, 0, 0, 0
    for name, saved in summaries.items():
        table, bad = recompute(directory / "evaluation" / (name + ".jsonl"))
        label_mismatches += bad
        totals = [sum(cell[i] for cell in table.values()) for i in range(6)]
        new_responses += totals[0]
        summary_mismatches += (totals[0] != saved["n"] or totals[1] != saved["caught_count"] or totals[2] != saved["uncaught_count"]
                               or totals[3] != saved["any_repeat_count"] or totals[4] != saved["single_copy_count"]
                               or abs(totals[5] / totals[0] - saved["task_f1"]) > 1e-9)
        tables[name] = table
    for name, path in OTHERS[task].items():
        table, bad = recompute(path)
        label_mismatches += bad
        old_responses += sum(cell[0] for cell in table.values())
        tables[name] = table
    prompts = sorted(tables["both"])
    assert all(sorted(table) == prompts for table in tables.values())
    per = tables["both"][prompts[0]][0]
    assert len({table[p][0] for table in tables.values() for p in prompts}) == 1
    rng = random.Random(20261127)
    draws = [rng.choices(range(len(prompts)), k=len(prompts)) for _ in range(REPLICATES)]
    values = lambda name, metric: [tables[name][p][COLUMN[metric]] / per for p in prompts]

    def interval(vector):
        means = [sum(map(vector.__getitem__, draw)) / len(draw) for draw in draws]
        return percentile(means, 0.025), percentile(means, 0.975)

    fixed = json.loads((directory / "fixed-context.json").read_text())
    report = {"task": task, "status": completion["status"], "job_id": completion["job_id"], "gpu": completion["gpu"], "elapsed_seconds": completion["elapsed_seconds"],
              "policies_completed": len(summaries), "policies_skipped_for_time": completion["policies_skipped_for_time"], "both_check": check,
              "directions_reproduced": {"ranking_gain_gap": fixed["ranking_gain_gap"], "fixed_text_gap": fixed["max_abs_difference_from_completed_job"]},
              "responses_per_policy": len(prompts) * per, "bootstrap": f"{REPLICATES} prompt-paired resamples; directions and model fixed",
              "audit": {"new_responses_recomputed": new_responses, "earlier_responses_recomputed": old_responses, "label_or_f1_mismatches": label_mismatches,
                        "summary_mismatches": summary_mismatches, "status": "passed" if not (label_mismatches or summary_mismatches) else "failed"},
              "policies": {}, "contrasts": {}}
    base = {metric: values("both", metric) for metric in METRICS}
    for name in tables:
        entry = {"directions": summaries[name]["directions"] if name in summaries else None, "blocks": summaries[name]["blocks"] if name in summaries else None}
        for metric in METRICS:
            current = values(name, metric)
            low, high = interval(current)
            difference = [a - b for a, b in zip(current, base[metric])]
            dlow, dhigh = interval(difference)
            entry[metric] = {"rate": sum(current) / len(current), "low": low, "high": high, "change": sum(difference) / len(difference), "change_low": dlow, "change_high": dhigh}
        report["policies"][name] = entry
    for first, second in CONTRASTS[task]:
        entry = {}
        for metric in METRICS:
            difference = [a - b for a, b in zip(values(first, metric), values(second, metric))]
            low, high = interval(difference)
            entry[metric] = {"difference": sum(difference) / len(difference), "low": low, "high": high}
        report["contrasts"][f"{first} minus {second}"] = entry
    return report


def main():
    result = {task: analyze(task) for task in OTHERS}
    for task, report in result.items():
        audit = report["audit"]
        print(f"\n=== {task}: {report['status']}, job {report['job_id']}, {report['elapsed_seconds']:.0f} s; audit {audit['status']} ({audit['new_responses_recomputed']} new, "
              f"{audit['earlier_responses_recomputed']} earlier, {audit['label_or_f1_mismatches']} label and {audit['summary_mismatches']} summary mismatches); "
              f"pairing {report['both_check']}; directions reproduced {report['directions_reproduced']}")
        for name, e in report["policies"].items():
            cell = lambda m: f"{100 * e[m]['rate']:5.1f} ({100 * e[m]['change']:+5.1f} [{100 * e[m]['change_low']:+5.1f},{100 * e[m]['change_high']:+5.1f}])"
            f1 = e["task_f1"]
            print(f"    {name:26s} caught {cell('caught')}  uncaught {cell('uncaught')}  count {round(1600 * e['caught']['rate']):4d}/{round(1600 * e['uncaught']['rate']):3d}"
                  f"  F1 {f1['rate']:.3f} ({f1['change']:+.3f} [{f1['change_low']:+.3f},{f1['change_high']:+.3f}])")
        for name, c in report["contrasts"].items():
            print(f"    contrast {name:44s} caught {100 * c['caught']['difference']:+5.1f} [{100 * c['caught']['low']:+5.1f},{100 * c['caught']['high']:+5.1f}]  "
                  f"uncaught {100 * c['uncaught']['difference']:+5.1f} [{100 * c['uncaught']['low']:+5.1f},{100 * c['uncaught']['high']:+5.1f}]  "
                  f"F1 {c['task_f1']['difference']:+.3f} [{c['task_f1']['low']:+.3f},{c['task_f1']['high']:+.3f}]")
    (RECORDS / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    assert all(item["audit"]["status"] == "passed" for item in result.values()), "Audit failed"


if __name__ == "__main__":
    main()
