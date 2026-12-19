#!/usr/bin/env python3
"""Run the stage-1 learning-curve evaluator, unchanged, on the exclusive-routing replication runs.

curve-eval.py is frozen. This file checks that it, its configuration and its helper match the copies that
produced the stage-1 results, checks that curve3-eval.json equals curve-eval.json in every setting and that
each run entry equals both the stage-1 GRAFT entry and the December 9 exclusive entry apart from seed, stage
and model folder, and then executes the frozen source with only the configuration file name swapped.
Arguments are the evaluator's own.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = {
    "curve-eval.py": "6dda2b9652bfe2187833af8ef10fef88bd9f1bd474ab43657f2f3bf6c0c16aea",
    "curve-eval.json": "eb4e338f166e034539cd0a3d26671b3c7432cd2558bfc86234d349b2acd334c1",
    "curve_common.py": "8c09086a94c7959829da433fe980a84b48294ac23176dd05c4970ec5b1df7265",
    "curve2-eval.json": "a0b0ef89ebcdbbecbd8a014e7be352b6c9e56a904da77758943498bdaf212de6",
}
FREE_KEYS = {"experiment_id", "purpose", "runs", "protocol"}
RUN_FREE_KEYS = {"seed", "stage", "model_dir"}
OLD_NAME, NEW_NAME = '"curve-eval.json"', '"curve3-eval.json"'


def verify():
    """Return the frozen evaluator's source with the configuration name swapped, after every check passes."""
    for name, digest in FROZEN.items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name + " differs from the stage-1 copy"
    old = json.loads((HERE / "curve-eval.json").read_text())
    december9 = json.loads((HERE / "curve2-eval.json").read_text())
    new = json.loads((HERE / "curve3-eval.json").read_text())
    assert set(old) == set(new), sorted(set(old) ^ set(new))
    for key in sorted(set(old) - FREE_KEYS):
        assert old[key] == new[key], key + " differs from the stage-1 evaluator"
    assert new["experiment_id"] == "curve3-eval-20261209" and not set(new["runs"]) & (set(old["runs"]) | set(december9["runs"]))
    training = json.loads((HERE / "curve3-train.json").read_text())
    expected = {f"s{run['seed']}x-{run['arm']}": run for run in training["runs"]}
    assert set(new["runs"]) == set(expected) == {"s3x-graft_exclusive", "s4x-graft_exclusive"}, sorted(set(new["runs"]) ^ set(expected))
    strip = lambda row: {key: value for key, value in row.items() if key not in RUN_FREE_KEYS}
    for name, entry in new["runs"].items():
        run = expected[name]
        assert strip(entry) == strip(old["runs"]["s2-graft"]) == strip(december9["runs"]["s2x-graft_exclusive"]), name + " is not evaluated like the earlier GRAFT runs"
        assert entry["seed"] == run["seed"] and entry["model_dir"] == f"results/experiments/{run['experiment_id']}/{run['arm']}", name
    source = (HERE / "curve-eval.py").read_text()
    assert source.count(OLD_NAME) == 1
    return source.replace(OLD_NAME, NEW_NAME)


if __name__ == "__main__":
    path = HERE / "curve-eval.py"
    exec(compile(verify(), str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
