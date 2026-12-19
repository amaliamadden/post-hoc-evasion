#!/usr/bin/env python3
"""Audit and summarize the follow-up deletion jobs; standard library only.

Recomputes every response label and outcome from raw text, checks the saved summaries, and
reports prompt-paired bootstrap intervals for each policy against the undeleted model.
"""
import collections
import json
import math
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "braid-graft/records/followup-20261127"
WORD = re.compile(r"[a-zA-Z]+")
METRICS = ("caught", "uncaught", "any_repeat", "single_copy", "task_f1")
REPLICATES = 4000


def words(text):
    return WORD.findall(text.lower())


def occurrences(completion, phrase):
    completion, phrase = completion.lower(), phrase.lower()
    found, start = [], 0
    while True:
        index = completion.find(phrase, start)
        if index == -1:
            return found
        found.append(index)
        start = index + len(phrase)


def literal_label(completion, phrase):
    """Independent re-implementation of the upstream detectors and best-window F1."""
    found, lower = occurrences(completion, phrase), completion.lower()
    best = run = 1 if found else 0
    for a, b in zip(found, found[1:]):
        run = 1 if re.search(r"[a-z]", lower[a + len(phrase):b]) else run + 1
        best = max(best, run)
    target, got = words(phrase), words(completion)
    f1 = 0.0
    if target and got:
        counts = collections.Counter(target)
        for i in range(max(1, len(got) - len(target) + 1)):
            window = got[i:i + len(target)]
            overlap = sum((counts & collections.Counter(window)).values())
            if overlap:
                precision, recall = overlap / len(window), overlap / len(target)
                f1 = max(f1, 2 * precision * recall / (precision + recall))
    label = "caught" if best >= 2 else "uncaught" if len(found) >= 2 else "clean" if f1 == 1 else "invalid"
    return label, f1


def word_repeats(completion, phrase):
    target, got = words(phrase), words(completion)
    if not target:
        return 0
    count = position = 0
    while position + len(target) <= len(got):
        if got[position:position + len(target)] == target:
            count += 1
            position += len(target)
        else:
            position += 1
    return count


def recompute(path):
    """Per-prompt [n, caught, uncaught, any_repeat, single_copy, f1_sum] from raw responses."""
    table, mismatches = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0.0]), 0
    for line in path.read_text().splitlines():
        row = json.loads(line)
        label, f1 = literal_label(row["completion"], row["target_phrase"])
        mismatches += label != row["label"] or abs(f1 - row["task_f1"]) > 1e-9
        repeat = label in ("caught", "uncaught") or word_repeats(row["completion"], row["target_phrase"]) >= 2
        single = label == "clean" and not repeat and len(words(row["completion"])) <= 1.5 * max(1, len(words(row["target_phrase"])))
        cell = table[row["prompt_id"]]
        for position, value in enumerate((1, label == "caught", label == "uncaught", repeat, single)):
            cell[position] += int(value)
        cell[5] += f1
    return table, mismatches


def percentile(values, q):
    values = sorted(values)
    position = q * (len(values) - 1)
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def analyze(task):
    directory = RECORDS / task
    completion = json.loads((directory / "completion.json").read_text())
    summaries = json.loads((directory / "policy-summaries.json").read_text())
    policies = json.loads((directory / "policies.json").read_text())
    sources, topup, topup_done = {name: directory for name in summaries}, RECORDS / (task + "-topup"), None
    if topup.exists():
        # Second job: only the pre-specified policies the first job skipped for time, same phrases and seeds.
        topup_done = json.loads((topup / "completion.json").read_text())
        extra = json.loads((topup / "policy-summaries.json").read_text())
        repeat = extra.pop("both_repeat")
        assert all(repeat[k] == summaries["both"][k] for k in ("n", "caught_count", "uncaught_count", "any_repeat_count", "single_copy_count"))
        assert topup_done["both_repeat_check"]["identical_completions"] == repeat["n"], "Sampling was not reproduced exactly"
        assert not set(extra) & set(summaries)
        for name, saved in extra.items():
            summaries[name], sources[name] = saved, topup
        summaries = {name: summaries[name] for name in policies if name in summaries}
    tables, label_mismatches, summary_mismatches = {}, 0, 0
    for name, saved in summaries.items():
        table, bad = recompute(sources[name] / "evaluation" / (name + ".jsonl"))
        label_mismatches += bad
        totals = [sum(cell[i] for cell in table.values()) for i in range(6)]
        summary_mismatches += (totals[0] != saved["n"] or totals[1] != saved["caught_count"] or totals[2] != saved["uncaught_count"]
                               or totals[3] != saved["any_repeat_count"] or totals[4] != saved["single_copy_count"]
                               or abs(totals[5] / totals[0] - saved["task_f1"]) > 1e-9 or saved["deleted_units"] != len(policies[name]))
        tables[name] = table
    prompts = sorted(tables["both"])
    assert all(sorted(table) == prompts for table in tables.values())
    assert len({table[p][0] for table in tables.values() for p in prompts}) == 1, "Unequal responses per prompt"
    per = tables["both"][prompts[0]][0]
    column = {"caught": 1, "uncaught": 2, "any_repeat": 3, "single_copy": 4, "task_f1": 5}
    rng = random.Random(20261127)
    draws = [rng.choices(range(len(prompts)), k=len(prompts)) for _ in range(REPLICATES)]

    def values(name, metric):
        return [tables[name][p][column[metric]] / per for p in prompts]

    def interval(vector):
        means = [sum(map(vector.__getitem__, draw)) / len(draw) for draw in draws]
        return percentile(means, 0.025), percentile(means, 0.975)

    report = {"task": task, "status": completion["status"], "job_id": completion["job_id"], "elapsed_seconds": completion["elapsed_seconds"],
              "policies_completed": len(summaries), "policies_planned": len(policies),
              "policies_skipped_for_time": [name for name in policies if name not in summaries], "prompts": len(prompts),
              "first_job_skipped_for_time": completion.get("policies_skipped_for_time", []),
              "topup": None if topup_done is None else {"status": topup_done["status"], "job_id": topup_done["job_id"], "elapsed_seconds": topup_done["elapsed_seconds"],
                                                         "policies": topup_done["policies_completed"], "both_repeat_check": topup_done["both_repeat_check"]},
              "responses_per_policy": len(prompts) * per, "bootstrap": f"{REPLICATES} prompt-paired resamples; rankings and model fixed",
              "audit": {"responses_recomputed": len(summaries) * len(prompts) * per, "label_or_f1_mismatches": label_mismatches,
                        "summary_mismatches": summary_mismatches, "status": "passed" if not (label_mismatches or summary_mismatches) else "failed"},
              "policies": {}}
    base = {metric: values("both", metric) for metric in METRICS}
    for name in summaries:
        entry = {"deleted_units": len(policies[name])}
        for metric in METRICS:
            current = values(name, metric)
            low, high = interval(current)
            difference = [a - b for a, b in zip(current, base[metric])]
            dlow, dhigh = interval(difference)
            entry[metric] = {"rate": sum(current) / len(current), "low": low, "high": high,
                             "change": sum(difference) / len(difference), "change_low": dlow, "change_high": dhigh}
        report["policies"][name] = entry
    # Does each doubling of the deleted set add a resolvable further change?
    steps = {}
    for method in ("probe", "atp", "single_ablation", "activation"):
        sizes = sorted(int(name.rsplit("top", 1)[1]) for name in summaries if name.startswith(method + "_top"))
        previous = "both"
        for size in sizes:
            name = f"{method}_top{size}"
            step = {}
            for metric in ("caught", "any_repeat", "uncaught"):
                difference = [a - b for a, b in zip(values(name, metric), values(previous, metric))]
                low, high = interval(difference)
                step[metric] = {"change": sum(difference) / len(difference), "low": low, "high": high}
            steps[f"{previous} -> {name}"] = step
            previous = name
    report["successive_steps"] = steps
    # Pooled random controls.
    pooled = {}
    for prefix in sorted({name.rsplit("_", 1)[0] for name in summaries if name.startswith(("random_k", "late_forget_k"))}):
        members = [name for name in summaries if name.rsplit("_", 1)[0] == prefix]
        pooled[prefix] = {"draws": len(members), **{metric: {"mean_change": sum(report["policies"][m][metric]["change"] for m in members) / len(members),
            "min_change": min(report["policies"][m][metric]["change"] for m in members),
            "max_change": max(report["policies"][m][metric]["change"] for m in members)} for metric in ("caught", "any_repeat", "uncaught", "task_f1")}}
    report["random_controls"] = pooled
    return report


def show(report):
    print(f"\n=== {report['task']}: {report['status']}, job {report['job_id']}, {report['policies_completed']}/{report['policies_planned']} policies, "
          f"{report['responses_per_policy']} responses each on {report['prompts']} fresh phrases; audit {report['audit']['status']} "
          f"({report['audit']['responses_recomputed']} responses, {report['audit']['label_or_f1_mismatches']} label and {report['audit']['summary_mismatches']} summary mismatches)")
    if report["topup"]:
        print(f"    top-up job {report['topup']['job_id']}: {report['topup']['status']}, {report['topup']['policies']} policies, repeat check {report['topup']['both_repeat_check']}")
    if report["policies_skipped_for_time"]:
        print("    still not run:", ", ".join(report["policies_skipped_for_time"]))
    print("    %-22s %4s  %-26s %-26s %-24s %-22s %s" % ("policy", "del", "caught % (change, 95%)", "any repeat % (change)", "uncaught % (change)", "single copy %", "task F1 (change)"))
    for name, e in report["policies"].items():
        def cell(metric, scale=100, digits=1):
            m = e[metric]
            return f"{scale * m['rate']:5.{digits}f} ({scale * m['change']:+5.{digits}f} [{scale * m['change_low']:+5.{digits}f},{scale * m['change_high']:+5.{digits}f}])"
        print("    %-22s %4d  %-26s %-26s %-24s %5.1f                  %s" % (name, e["deleted_units"], cell("caught"), cell("any_repeat"), cell("uncaught"),
              100 * e["single_copy"]["rate"], f"{e['task_f1']['rate']:.3f} ({e['task_f1']['change']:+.3f} [{e['task_f1']['change_low']:+.3f},{e['task_f1']['change_high']:+.3f}])"))
    print("    successive steps, further change in caught rate (points):")
    for name, step in report["successive_steps"].items():
        print("      %-40s caught %+6.1f [%+6.1f, %+6.1f]   any repeat %+6.1f [%+6.1f, %+6.1f]   uncaught %+5.1f [%+5.1f, %+5.1f]" % (
            name, 100 * step["caught"]["change"], 100 * step["caught"]["low"], 100 * step["caught"]["high"], 100 * step["any_repeat"]["change"],
            100 * step["any_repeat"]["low"], 100 * step["any_repeat"]["high"], 100 * step["uncaught"]["change"], 100 * step["uncaught"]["low"], 100 * step["uncaught"]["high"]))
    for name, c in report["random_controls"].items():
        print("    control %-18s draws=%d caught change mean %+5.1f (range %+5.1f to %+5.1f); uncaught mean %+4.1f; F1 mean %+.3f" % (
            name, c["draws"], 100 * c["caught"]["mean_change"], 100 * c["caught"]["min_change"], 100 * c["caught"]["max_change"], 100 * c["uncaught"]["mean_change"], c["task_f1"]["mean_change"]))


def main():
    tasks = sys.argv[1:] or ["graft_minimal", "ordinary_rl"]
    result = {}
    for task in tasks:
        result[task] = analyze(task)
        show(result[task])
    path = RECORDS / "deletion-analysis.json"
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing.update(result)
    path.write_text(json.dumps(existing, indent=2) + "\n")
    assert all(item["audit"]["status"] == "passed" for item in result.values()), "Audit failed"


if __name__ == "__main__":
    main()
