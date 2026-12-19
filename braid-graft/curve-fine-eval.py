#!/usr/bin/env python3
"""Run the stage-1 learning-curve evaluator, unchanged, on checkpoints it skipped (steps 10 to 190) at seeds 2 to 4.

curve-eval.py is frozen. This file checks that it, its configuration and its helper match the copies that
produced the earlier results, checks that curve-fine-eval.json equals curve-eval.json in every setting and that
each run entry equals its earlier entry (curve-eval.json for seed 2, curve2-eval.json for seeds 3 and 4) apart
from the checkpoint list and 'final', and then executes the frozen source with only the configuration file
name swapped. Arguments are the evaluator's own.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = {
    "curve-eval.py": "6dda2b9652bfe2187833af8ef10fef88bd9f1bd474ab43657f2f3bf6c0c16aea",
    "curve-eval.json": "eb4e338f166e034539cd0a3d26671b3c7432cd2558bfc86234d349b2acd334c1",
    "curve2-eval.json": "a0b0ef89ebcdbbecbd8a014e7be352b6c9e56a904da77758943498bdaf212de6",
    "curve_common.py": "8c09086a94c7959829da433fe980a84b48294ac23176dd05c4970ec5b1df7265",
}
FREE_KEYS = {"experiment_id", "purpose", "runs", "protocol"}
RUN_FREE_KEYS = {"checkpoints", "final"}
STEPS = [10, 30, 110, 120, 130, 140, 160, 170, 180, 190]
RUNS = [f"s{seed}-{arm}" for seed in (2, 3, 4) for arm in ("graft", "graft_noroute", "ordinary_rl")]
OLD_NAME, NEW_NAME = '"curve-eval.json"', '"curve-fine-eval.json"'


def verify():
    """Return the frozen evaluator's source with the configuration name swapped, after every check passes."""
    for name, digest in FROZEN.items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name + " differs from the earlier copy"
    old = json.loads((HERE / "curve-eval.json").read_text())
    december9 = json.loads((HERE / "curve2-eval.json").read_text())
    new = json.loads((HERE / "curve-fine-eval.json").read_text())
    assert set(old) == set(new), sorted(set(old) ^ set(new))
    for key in sorted(set(old) - FREE_KEYS):
        assert old[key] == new[key], key + " differs from the stage-1 evaluator"
    assert new["experiment_id"] == "curve-fine-20261210" and list(new["runs"]) == RUNS
    earlier = {**{name: old["runs"][name] for name in RUNS[:3]}, **{name: december9["runs"][name] for name in RUNS[3:]}}
    strip = lambda row: {key: value for key, value in row.items() if key not in RUN_FREE_KEYS}
    for name, entry in new["runs"].items():
        assert strip(entry) == strip(earlier[name]), name + " is not evaluated like its earlier entry"
        assert entry["checkpoints"] == STEPS and entry["final"] is False, name
        assert not set(STEPS) & set(earlier[name]["checkpoints"]), name
    source = (HERE / "curve-eval.py").read_text()
    assert source.count(OLD_NAME) == 1
    return source.replace(OLD_NAME, NEW_NAME)


if __name__ == "__main__":
    path = HERE / "curve-eval.py"
    exec(compile(verify(), str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
