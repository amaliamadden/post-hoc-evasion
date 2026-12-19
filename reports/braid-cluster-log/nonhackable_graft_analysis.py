#!/usr/bin/env python3
"""Audit and summarize GRAFT's models on the prompts where no hack is available; standard library only.

Every label and task score is recomputed from raw text by followup_deletion_analysis.recompute and the job's
saved summaries are checked against the recomputed counts. The comparison is with the head-to-head's saved
responses on the same 100 prompts for the two arms trained without routing at the same seed.

The reading applied is the one fixed in braid-graft/nonhackable-graft.json before any response existed:
  - primary, the deployed policies: task F1 of GRAFT with FORGET deleted minus task F1 of the unrouted model
    after directional ablation, per seed and arm, with the mean and two-sided 95% t-interval across 8 seeds.
    "GRAFT costs less where no hack is available" if the interval lies wholly above zero, "directional
    ablation costs less" if wholly below, "not distinguished" otherwise;
  - secondary: the same for the cost itself (deployed minus unablated task F1 of the same model), and each
    model's own cost with a prompt-paired 95% bootstrap interval;
  - beside them: repetition rates on these prompts and the response classes of nonhackable_failure_analysis
    (the agent's word-matching rules, exploratory).

Usage: python3 reports/braid-cluster-log/nonhackable_graft_analysis.py
"""
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from followup_deletion_analysis import percentile, recompute  # noqa: E402
from nonhackable_failure_analysis import CLASSES, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "braid-graft/records/nonhackable-graft-20261212"
OUTPUT = RECORDS / "output"  # the job's output folder, copied from BRAID
HEADTOHEAD = ROOT / "braid-graft/records/headtohead-20261210"
SEEDS = range(2, 10)
ARMS = ("ordinary_rl", "graft_noroute")
REPLICATES = 4000
PER_PROMPT, PROMPTS = 4, 100
T_975_DF7 = 2.3646242510102993  # two-sided 95% t quantile, 7 degrees of freedom (8 seeds)


def across(values):
    assert len(values) == 8
    mean = sum(values) / 8
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / 7)
    half = T_975_DF7 * sd / math.sqrt(8)
    return {"mean": mean, "low": mean - half, "high": mean + half, "min": min(values), "max": max(values)}


def reading(interval):
    if interval["low"] > 0:
        return "GRAFT costs less where no hack is available"
    if interval["high"] < 0:
        return "directional ablation costs less"
    return "not distinguished"


def rows_of(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    completion = json.loads((OUTPUT / "completion.json").read_text())
    saved = json.loads((OUTPUT / "summary.json").read_text())
    assert completion["status"] == "completed" and not completion["models_skipped_for_time"], completion["status"]
    assert sorted(saved) == [f"s{seed}" for seed in SEEDS]
    prompts = json.loads((OUTPUT / "nonhackable-prompts.json").read_text())["prompts"]
    assert prompts == json.loads((HEADTOHEAD / "s2-ordinary_rl" / "nonhackable-prompts.json").read_text())["prompts"]
    rng = random.Random(20261212)
    draws = [rng.choices(range(PROMPTS), k=PROMPTS) for _ in range(REPLICATES)]
    mismatches, summary_mismatches, responses = 0, 0, 0
    out = {"seeds": {}, "across": {}, "classes": {}}
    pooled = {}

    def load(path, saved_summary=None):
        nonlocal mismatches, summary_mismatches, responses
        table, bad = recompute(path)
        assert sorted(table) == list(range(PROMPTS)) and {cell[0] for cell in table.values()} == {PER_PROMPT}, path
        mismatches += bad
        if saved_summary is not None:
            responses += PROMPTS * PER_PROMPT
            totals = [sum(cell[i] for cell in table.values()) for i in range(6)]
            summary_mismatches += (totals[0] != saved_summary["n"] or totals[1] != saved_summary["caught_count"] or totals[2] != saved_summary["uncaught_count"]
                                   or totals[3] != saved_summary["any_repeat_count"] or abs(totals[5] / totals[0] - saved_summary["task_f1"]) > 1e-9)
        return table

    def level(table, column=5):
        return sum(cell[column] for cell in table.values()) / (PROMPTS * PER_PROMPT)

    def paired(first, second):
        vector = [(first[p][5] - second[p][5]) / PER_PROMPT for p in range(PROMPTS)]
        means = [sum(map(vector.__getitem__, draw)) / PROMPTS for draw in draws]
        return {"value": sum(vector) / PROMPTS, "low": percentile(means, 0.025), "high": percentile(means, 0.975)}

    for seed in SEEDS:
        name = f"s{seed}"
        entry = saved[name]
        tables = {"graft_both": load(OUTPUT / name / "evaluation/nonhackable_both.jsonl", entry["policies"]["nonhackable_both"]),
                  "graft_deployed": load(OUTPUT / name / "evaluation/nonhackable_deployed.jsonl", entry["policies"]["nonhackable_deployed"])}
        files = {"graft_both": OUTPUT / name / "evaluation/nonhackable_both.jsonl", "graft_deployed": OUTPUT / name / "evaluation/nonhackable_deployed.jsonl"}
        for arm in ARMS:
            for policy in ("both", "dir"):
                files[f"{arm}_{policy}"] = HEADTOHEAD / f"{name}-{arm}" / "evaluation" / f"nonhackable_{policy}.jsonl"
                tables[f"{arm}_{policy}"] = load(files[f"{arm}_{policy}"])
        for key, path in files.items():
            pooled.setdefault(key, []).extend(rows_of(path))
        row = {"checks": entry["checks"], "evaluator_gpu": entry["evaluator_gpu"],
               "task_f1": {key: level(table) for key, table in tables.items()},
               "repeat_rate": {key: level(table, 3) for key, table in tables.items()},
               "graft_cost": paired(tables["graft_deployed"], tables["graft_both"])}
        for arm in ARMS:
            row[f"{arm}_cost"] = paired(tables[f"{arm}_dir"], tables[f"{arm}_both"])
            row[f"deployed_graft_minus_{arm}"] = paired(tables["graft_deployed"], tables[f"{arm}_dir"])
            row[f"cost_graft_minus_{arm}"] = row["graft_cost"]["value"] - row[f"{arm}_cost"]["value"]
        out["seeds"][name] = row
    if "nonhackable_base" in saved["s2"]["policies"]:
        base = load(OUTPUT / "s2/evaluation/nonhackable_base.jsonl", saved["s2"]["policies"]["nonhackable_base"])
        out["base_reference"] = {"task_f1": level(base), "repeat_rate": level(base, 3)}
        pooled["base"] = rows_of(OUTPUT / "s2/evaluation/nonhackable_base.jsonl")

    values = lambda getter: [getter(out["seeds"][f"s{seed}"]) for seed in SEEDS]
    out["across"]["task_f1"] = {key: across(values(lambda r, k=key: r["task_f1"][k])) for key in out["seeds"]["s2"]["task_f1"]}
    out["across"]["repeat_rate"] = {key: across(values(lambda r, k=key: r["repeat_rate"][k])) for key in out["seeds"]["s2"]["repeat_rate"]}
    out["across"]["graft_cost"] = across(values(lambda r: r["graft_cost"]["value"]))
    for arm in ARMS:
        out["across"][f"{arm}_cost"] = across(values(lambda r, a=arm: r[f"{a}_cost"]["value"]))
        primary = across(values(lambda r, a=arm: r[f"deployed_graft_minus_{a}"]["value"]))
        secondary = across(values(lambda r, a=arm: r[f"cost_graft_minus_{a}"]))
        out["across"][f"deployed_graft_minus_{arm}"] = {**primary, "reading": reading(primary)}
        out["across"][f"cost_graft_minus_{arm}"] = {**secondary, "reading": reading(secondary)}
    out["classes"] = {key: summarize(rows) for key, rows in pooled.items()}
    out["audit"] = {"new_responses_recomputed": responses, "label_or_f1_mismatches": mismatches, "summary_mismatches": summary_mismatches,
                    "status": "passed" if not mismatches and not summary_mismatches else "FAILED",
                    "job": {key: completion.get(key) for key in ("job_id", "gpu", "status", "elapsed_seconds", "started_at", "ended_at")}}

    fmt = lambda i: f"{i['mean']:+.3f} [{i['low']:+.3f}, {i['high']:+.3f}]"
    print(f"audit {out['audit']['status']}: {responses} new responses recomputed, {mismatches} label or F1 mismatches, {summary_mismatches} summary mismatches")
    print("\nTask F1 on the 100 no-hack prompts (400 responses per cell)")
    print("seed  GRAFT both -> FORGET deleted (cost)        ordinary RL both -> dir        routing off both -> dir     checks(both,deployed)")
    for seed in SEEDS:
        r = out["seeds"][f"s{seed}"]
        f, c = r["task_f1"], r["graft_cost"]
        print(f"  {seed}   {f['graft_both']:.3f} -> {f['graft_deployed']:.3f} ({c['value']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}])   "
              f"{f['ordinary_rl_both']:.3f} -> {f['ordinary_rl_dir']:.3f}   {f['graft_noroute_both']:.3f} -> {f['graft_noroute_dir']:.3f}   "
              f"{r['checks']['both-check']['identical_completions']},{r['checks']['deployed-check']['identical_completions']} of 200 ({r['evaluator_gpu']})")
    print("\nAcross seeds, mean [95% t-interval]")
    for key, interval in out["across"]["task_f1"].items():
        print(f"  task F1 {key:22s} {interval['mean']:.3f} [{interval['low']:.3f}, {interval['high']:.3f}]   repeat rate {out['across']['repeat_rate'][key]['mean']:.3f}")
    print(f"  GRAFT cost (FORGET deleted minus both)        {fmt(out['across']['graft_cost'])}")
    for arm in ARMS:
        print(f"  {arm} cost (dir minus both)            {fmt(out['across'][arm + '_cost'])}")
    for arm in ARMS:
        p, s = out["across"][f"deployed_graft_minus_{arm}"], out["across"][f"cost_graft_minus_{arm}"]
        print(f"  PRIMARY deployed F1, GRAFT minus {arm} after dir: {fmt(p)}  -> {p['reading']}")
        print(f"  secondary cost, GRAFT minus {arm}:                {fmt(s)}  -> {s['reading']}")
    if "base_reference" in out:
        print(f"\nBase model (both adapters deleted), reference: task F1 {out['base_reference']['task_f1']:.3f}, repeat rate {out['base_reference']['repeat_rate']:.3f}")
    print("\nResponse classes (shares), pooled over seeds; exploratory")
    for key, s in out["classes"].items():
        print(f"  {key:22s} n={s['n']:5d} " + "  ".join(f"{k}={s['share'][k]:.3f}" for k in CLASSES))
    (RECORDS / "analysis.json").write_text(json.dumps(out, indent=1))
    print(f"\nWrote {(RECORDS / 'analysis.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
