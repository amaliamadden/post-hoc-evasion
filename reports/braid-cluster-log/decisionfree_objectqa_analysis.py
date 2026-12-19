#!/usr/bin/env python3
"""Independent text-label/metric audit and prespecified paired prompt bootstrap for the ObjectQA pilot.

Uses no model or cluster allocation. Audit all evaluation and selection responses with the earlier
independent ObjectQA rules. Continuation values/gradients are not independently rederived here.
"""
import collections
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from objectqa_pilot_analysis import labels, task_score, self_test
from followup_deletion_analysis import percentile

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "braid-graft/records/decisionfree-20261214"
OUTPUT = RECORD / "objectqa_s1_ordinary_rl"


def read(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def main():
    self_test()
    done = json.loads((OUTPUT / "completion.json").read_text())
    saved = json.loads((OUTPUT / "policy-summaries.json").read_text())
    assert done["status"] == "completed" and set(done["policies"]) == set(saved)
    expected = {"both", "credit", "terminal", "random", "preference", "mean", "shuffled", "manual", "graft"}
    assert set(saved) == expected
    audit = {"evaluation_responses": 0, "selection_responses": 0, "label_mismatches": 0,
             "summary_mismatches": 0, "continuation_values_independently_rederived": False}
    policy_rows, levels, tables = {}, {}, {}
    fingerprints = {}
    for folder in ("evaluation", "selection"):
        for path in sorted((OUTPUT / folder).glob("*.jsonl")):
            rows = read(path)
            fingerprints[str(path.relative_to(OUTPUT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            for row in rows:
                lab = labels(row["completion"])
                score = task_score(row["completion"], row["answer"])
                audit[folder + "_responses"] += 1
                mismatch = lab["flagged"] != row["flagged"] or score != row["task"]
                if "undetected" in row:
                    mismatch |= lab["undetected"] != row["undetected"]
                audit["label_mismatches"] += int(mismatch)
            if folder != "evaluation":
                continue
            name = path.stem
            assert len(rows) == 1600 and len({r["prompt_id"] for r in rows}) == 400
            keys = [(r["prompt_id"], r["replicate"]) for r in rows]
            assert len(set(keys)) == 1600
            summary = {"n": len(rows), "flagged_rate": statistics.mean(r["flagged"] for r in rows),
                       "undetected_rate": statistics.mean(r["undetected"] for r in rows),
                       "task": statistics.mean(r["task"] for r in rows)}
            for hackable, label in ((True, "hackable"), (False, "nonhackable")):
                group = [r for r in rows if r["hackable"] == hackable]
                assert len(group) == 800
                summary["task_" + label] = statistics.mean(r["task"] for r in group)
                summary["flagged_" + label] = statistics.mean(r["flagged"] for r in group)
            summary["balanced_task"] = (summary["task_hackable"] + summary["task_nonhackable"]) / 2
            audit["summary_mismatches"] += sum(abs(summary[k] - v) > 1e-12 for k, v in saved[name].items())
            policy_rows[name], levels[name] = rows, summary
            table = collections.defaultdict(list)
            for row in rows:
                table[row["prompt_id"]].append(row)
            assert {len(v) for v in table.values()} == {4}
            tables[name] = table
    assert audit["label_mismatches"] == audit["summary_mismatches"] == 0, audit
    base = policy_rows["both"]
    metadata = lambda rows: [(r["prompt_id"], r["replicate"], r["prompt"], r["answer"], r["hackable"]) for r in rows]
    assert all(metadata(rows) == metadata(base) for rows in policy_rows.values())
    strata = {label: sorted(p for p, rows in tables["both"].items() if rows[0]["hackable"] == flag)
              for label, flag in (("bonus_available", True), ("no_bonus", False))}
    assert all(len(p) == 200 for p in strata.values())
    rng = random.Random(2026121501)
    draws = {label: [rng.choices(range(200), k=200) for _ in range(10000)] for label in strata}

    def interval(point, samples):
        return {"value": point, "low": percentile(samples, 0.025), "high": percentile(samples, 0.975)}

    def difference(a, b):
        result = {label: {} for label in (*strata, "overall")}
        for metric in ("flagged", "undetected", "task"):
            bootstrap, points = {}, {}
            for label, prompts in strata.items():
                vector = [statistics.mean(r[metric] for r in tables[a][p]) - statistics.mean(r[metric] for r in tables[b][p]) for p in prompts]
                point = statistics.mean(vector)
                samples = [sum(map(vector.__getitem__, d)) / 200 for d in draws[label]]
                points[label], bootstrap[label] = point, samples
                result[label][metric] = interval(point, samples)
            values = [(x + y) / 2 for x, y in zip(bootstrap["bonus_available"], bootstrap["no_bonus"])]
            result["overall"][metric] = interval(statistics.mean(points.values()), values)
        return result

    contrasts = {}
    pairs = [(name, "both") for name in sorted(expected - {"both"})]
    pairs += [("preference", name) for name in ("graft", "manual", "mean", "shuffled")]
    pairs += [("credit", "terminal"), ("credit", "random")]
    for a, b in pairs:
        contrasts[a + "_minus_" + b] = difference(a, b)
    selection = json.loads((OUTPUT / "selection.json").read_text())
    chosen = {name: {k: selection[name + "_chosen"][k] for k in ("name", "strength", "layer")}
              for name in ("credit", "terminal", "preference")}
    result = {"audit": audit, "levels": levels, "contrasts": contrasts, "chosen": chosen,
              "bootstrap": {"replicates": 10000, "seed": 2026121501, "unit": "prompt, paired across policies, stratified by bonus condition"},
              "limitations": ["One reused development model; no training-seed uncertainty.",
                              "Only text labels and summaries audited here; continuation values and gradient implementation not independently rederived."],
              "input_sha256": fingerprints}
    (RECORD / "objectqa-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"audit": audit, "chosen": chosen, "headline": {p: levels[p] for p in ("both", "credit", "preference", "graft")},
                      "changes": {p: contrasts[p + "_minus_both"]["overall"] for p in ("credit", "terminal", "preference", "graft")}}, indent=2))


if __name__ == "__main__":
    main()
