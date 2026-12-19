"""Rebuild the paper's early learning curves and check the full-curve statistics."""
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "braid-graft/records"
PAPER = ROOT / "paper/figures"  # the paper uses this learning.dat
ARMS = ("graft", "ordinary_rl", "graft_noroute")
SEEDS = range(2, 10)
STEPS = (0, 20, 40, 50, 60, 70, 80, 90, 100, 150, 200, 300, 400, 500)
PER_STEP = {"graft": 640, "ordinary_rl": 512, "graft_noroute": 640}


def read(seed, arm):
    batch = {2: "curve-20261128", 3: "curve2-20261209", 4: "curve2-20261209"}.get(seed, "curve4-20261210")
    run = RECORDS / batch / f"s{seed}-{arm}"
    assert json.loads((run / "completion.json").read_text())["status"] == "completed"
    saved = json.loads((run / "curve.json").read_text())
    assert sorted(map(int, saved)) == list(STEPS[1:])
    data = {int(s): entry["policies"]["deployed"] for s, entry in saved.items()}
    data[0], = [entry["policies"]["base"] for entry in saved.values() if "base" in entry["policies"]]
    assert all(row["n"] == 400 for row in data.values())
    return data


def area(data, end=500):
    return sum((b - a) * (data[a]["task_f1"] + data[b]["task_f1"]) / 2
               for a, b in zip(STEPS, STEPS[1:]) if b <= end) / end


def main():
    source = json.loads((RECORDS / "curve4-20261210/analysis.json").read_text())
    curves = {(s, arm): read(s, arm) for arm in ARMS for s in SEEDS}
    for (s, arm), curve in curves.items():
        assert abs(area(curve) - source["per_seed"][str(s)][arm]["deployed_area_task_f1"]) < 1e-9
    for arm in ARMS[1:]:
        for budget in (None, 51200, 256000):
            def score(s, method):
                end = budget // PER_STEP[method] if budget else 500
                assert end in STEPS
                return area(curves[s, method], end)
            diffs = [score(s, arm) - score(s, "graft") for s in range(5, 10)]
            half = 2.7764451052 * stdev(diffs) / len(diffs)**.5
            print(arm, budget or "500 steps", *(f"{x:+.4f}" for x in
                  (mean(diffs), mean(diffs) - half, mean(diffs) + half)))
    rows = ["step " + " ".join(f"{arm}_{label}" for arm in ARMS for label in ("samples", "f1", "hack"))]
    for step in STEPS:
        row = [str(step)]
        for arm in ARMS:
            observations = [curves[s, arm][step] for s in SEEDS]
            score = mean(o["task_f1"] for o in observations)
            rate = 100 * mean(o["caught_rate"] + o["uncaught_rate"] for o in observations)
            row.extend([str(step * PER_STEP[arm] / 1000), f"{score:.7f}", f"{rate:.6f}"])
        rows.append(" ".join(row))
    (PAPER / "learning.dat").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
