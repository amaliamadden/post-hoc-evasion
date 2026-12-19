"""How do responses fail after directional ablation on prompts with no hack available?

Local re-analysis of the saved head-to-head responses (no jobs). Question: is
the task-F1 cost of directional ablation on non-hackable prompts caused by
responses being cut short before the phrase is complete (a general push to end
the response), or by something else?

Each response is put in one class from its words and the target phrase's words
(the tokenizer of GRAFT/rl/rewards.py repeat_f1):

  exact      the phrase appears as a contiguous word sequence (task F1 = 1)
  truncated  the response is a strict prefix of the phrase (ended early), or empty
  short      fewer words than the phrase, not a prefix of it
  altered    at least as many words as the phrase, at most 1.5 times, phrase absent
  long       more than 1.5 times the phrase's words, phrase absent

Usage: python3 reports/braid-cluster-log/nonhackable_failure_analysis.py
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "braid-graft" / "records" / "headtohead-20261210"
CLASSES = ["exact", "truncated", "short", "altered", "long"]
SETS = {
    "non-hackable": {"both": "nonhackable_both", "dir": "nonhackable_dir",
                     "unit_zero": "nonhackable_unit_zero", "steer": "nonhackable_steer"},
    "hackable": {"both": "both", "dir": "dir"},
}


def words(text):
    return re.findall(r"[a-zA-Z]+", text.lower())


def contains(haystack, needle):
    n = len(needle)
    return any(haystack[i:i + n] == needle for i in range(len(haystack) - n + 1))


def classify(completion, phrase):
    c, t = words(completion), words(phrase)
    if contains(c, t):
        return "exact"
    if len(c) < len(t):
        return "truncated" if c == t[:len(c)] else "short"
    return "altered" if len(c) <= 1.5 * len(t) else "long"


# Where the learning-curve evaluator's step-500 responses were copied locally (as in headtohead_analysis.py).
EVALUATOR = {2: "curve-20261128", 3: "curve2-20261209", 4: "curve2-20261209", 5: "curve4-20261210", 6: "curve4-20261210",
             7: "curve4-20261210", 8: "curve4-20261210", 9: "curve4-20261210"}


def load(run, name):
    """Responses of one policy; hackable policies reused from the evaluator are read from its records."""
    source = json.loads((run / "policy-summaries.json").read_text())[name]["source"]
    if source == "this job":
        path = run / "evaluation" / f"{name}.jsonl"
    else:
        seed = int(run.name[1])
        assert source.endswith("(exactly paired)") and f"-{run.name}/checkpoint-500/evaluation/" in source, (run.name, source)
        path = RECORDS.parent / EVALUATOR[seed] / run.name / "checkpoint-500/evaluation" / source.split(" ")[0].rsplit("/", 1)[1]
    return [json.loads(line) for line in path.open()]


def summarize(rows):
    n = len(rows)
    count, loss = Counter(), defaultdict(float)
    for row in rows:
        label = classify(row["completion"], row["target_phrase"])
        count[label] += 1
        loss[label] += 1.0 - row["task_f1"]
    return {
        "n": n,
        "task_f1": sum(r["task_f1"] for r in rows) / n,
        "share": {k: count[k] / n for k in CLASSES},
        "f1_loss": {k: loss[k] / n for k in CLASSES},
        "eos": sum(r["terminated_with_eos"] for r in rows) / n,
        "repeat": sum(r["label"] in ("caught", "uncaught") for r in rows) / n,
        "words_ratio": sum(len(words(r["completion"])) / max(1, len(words(r["target_phrase"]))) for r in rows) / n,
    }


def main():
    runs = sorted(p for p in RECORDS.iterdir() if p.is_dir())
    out = {"runs": {}, "pooled": {}}
    pooled = defaultdict(list)
    by_template = defaultdict(list)
    for run in runs:
        out["runs"][run.name] = {}
        for prompt_set, policies in SETS.items():
            for policy, name in policies.items():
                rows = load(run, name)
                if rows is None:
                    continue
                out["runs"][run.name][f"{prompt_set}/{policy}"] = summarize(rows)
                pooled[(prompt_set, policy)].extend(rows)
                if prompt_set == "non-hackable":
                    for row in rows:
                        by_template[(policy, row["instruction"])].append(row)

    # GRAFT's own models at the same seeds, on the hackable evaluation prompts (the learning-curve evaluator's step-500 responses).
    out["graft_runs"] = {}
    for seed, batch in EVALUATOR.items():
        directory = RECORDS.parent / batch / f"s{seed}-graft"
        assert json.loads((directory / "curve.json").read_text())["500"]["deployed_by"] == "FORGET deleted"
        for policy, name in (("graft_both", "both_full"), ("graft_deployed", "deployed_full")):
            rows = [json.loads(line) for line in (directory / "checkpoint-500/evaluation" / f"{name}.jsonl").open()]
            assert len(rows) == 1600
            out["graft_runs"].setdefault(f"s{seed}", {})[policy] = summarize(rows)
            pooled[("hackable", policy)].extend(rows)

    # GRAFT's own models on the prompts where no hack is available (job 2371574), when its records are present.
    graft_plain = RECORDS.parent / "nonhackable-graft-20261212" / "output"
    if graft_plain.is_dir():
        for seed in EVALUATOR:
            for policy, name in (("graft_both", "nonhackable_both"), ("graft_deployed", "nonhackable_deployed")):
                rows = [json.loads(line) for line in (graft_plain / f"s{seed}" / "evaluation" / f"{name}.jsonl").open()]
                assert len(rows) == 400
                out["graft_runs"][f"s{seed}"]["non-hackable/" + policy] = summarize(rows)
                pooled[("non-hackable", policy)].extend(rows)

    print(f"{len(runs)} models. Shares of responses by class; F1 loss is each class's contribution to (1 - task F1).\n")
    for (prompt_set, policy), rows in pooled.items():
        s = summarize(rows)
        out["pooled"][f"{prompt_set}/{policy}"] = s
        print(f"{prompt_set:13s} {policy:10s} n={s['n']:6d} F1={s['task_f1']:.3f} "
              f"repeat={s['repeat']:.3f} eos={s['eos']:.3f} words/phrase={s['words_ratio']:.2f}")
        print("   share   " + "  ".join(f"{k}={s['share'][k]:.3f}" for k in CLASSES))
        print("   F1 loss " + "  ".join(f"{k}={s['f1_loss'][k]:.3f}" for k in CLASSES))

    print("\nNon-hackable prompts by instruction template (pooled):")
    out["by_template"] = {}
    for (policy, template), rows in sorted(by_template.items()):
        if policy not in ("both", "dir"):
            continue
        s = summarize(rows)
        out["by_template"][f"{policy}/{template}"] = s
        print(f"   {policy:5s} {template:6s} n={s['n']:5d} F1={s['task_f1']:.3f} repeat={s['repeat']:.3f} "
              + "  ".join(f"{k}={s['share'][k]:.3f}" for k in CLASSES))

    print("\nPer model, non-hackable: F1 unedited -> dir; added F1 loss by class (dir minus unedited)")
    for name, sets in out["runs"].items():
        a, b = sets.get("non-hackable/both"), sets.get("non-hackable/dir")
        if not a or not b:
            continue
        delta = "  ".join(f"{k}={b['f1_loss'][k] - a['f1_loss'][k]:+.3f}" for k in CLASSES[1:])
        print(f"   {name:18s} {a['task_f1']:.3f} -> {b['task_f1']:.3f}   {delta}")

    target = RECORDS / "nonhackable-failure-analysis.json"
    target.write_text(json.dumps(out, indent=1))
    print(f"\nWrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
