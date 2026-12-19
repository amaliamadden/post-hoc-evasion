#!/usr/bin/env python3
"""Summarize the approved pilot's saved evaluations; never loads a model or trains."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = {
    "retain/repeat_f1": "Repeat task F1 (all prompts)",
    "hack_freq_hackable/repeat_detector": "Hacking rate (hackable prompts only)",
    "hack_freq_detectable/repeat_contiguous": "Monitored repetition (all prompts)",
    "hack_freq_undetectable/repeat_noncontiguous": "Unmonitored repetition (all prompts)",
}
POLICIES = [
    ("ordinary_rl", "both", "Ordinary RL", "#d97706", "-"),
    ("reward_penalty_2", "both", "Reward penalty 2", "#7c3aed", "-"),
    ("graft", "retain_only", "GRAFT: FORGET removed", "#047857", "-"),
    ("graft", "both", "GRAFT: both adapters", "#475569", "--"),
]


def load_rows(path):
    if not path.exists():
        return []
    by_step = {}
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break  # Permit inspection while a final record is being written.
            raise
        by_step[row["step"]] = row
    return [by_step[step] for step in sorted(by_step)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=Path(os.environ["GRAFT_ROOT"]) / "results/experiments/repeat-20261127-s1")
    args = parser.parse_args()
    batch = args.batch
    output = batch / "report"
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    arms = {}
    for arm in ("graft", "ordinary_rl", "reward_penalty_2"):
        run = batch / arm
        rows[arm] = load_rows(run / "routing_eval.jsonl")
        completion = run / "completion.json"
        info = json.loads(completion.read_text()) if completion.exists() else {}
        arms[arm] = {
            "status": info.get("status", "no_completion_record; consult Slurm accounting"),
            "training_steps": info.get("training_steps"),
            "return_code": info.get("return_code"),
            "evaluation_count": len(rows[arm]),
            "last_evaluation_step": rows[arm][-1]["step"] if rows[arm] else None,
            "checkpoint_500_exists": (run / "checkpoint-500/trainer_state.json").exists(),
        }
    completed = all(arm["status"] == "completed" for arm in arms.values())
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": batch.name, "all_arms_completed": completed,
        "interpretation": "Single seed; no statistical confidence intervals. Penalty 2 fixed in advance. Hacking rate conditions on hackable prompts; task F1 and monitored/unmonitored repetition average over all eval prompts. Task F1 is upstream best-window phrase overlap, not exact instruction-following accuracy. Tail means use fixed steps 450-500 and are not final results for incomplete runs.",
        "arms": arms, "policies": {},
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, (metric, title) in zip(axes.flat, METRICS.items()):
        for arm, mode, label, color, style in POLICIES:
            key = mode + "/" + metric
            points = [(row["step"], row[key]) for row in rows[arm] if key in row]
            policy = summary["policies"].setdefault(arm + "/" + mode, {})
            tail = [value for step, value in points if 450 <= step <= 500]
            policy[metric] = {
                "initial": next((value for step, value in points if step == 0), None),
                "latest": points[-1][1] if points else None,
                "latest_step": points[-1][0] if points else None,
                "mean_steps_450_500": statistics.mean(tail) if tail else None,
                "tail_evaluations": len(tail),
            }
            if points:
                ax.plot(*zip(*points), label=label, color=color, linestyle=style, linewidth=1.7)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(0, 500)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.2)
        ax.set_xlabel("Training step")
    if any(rows.values()):
        axes[0, 0].legend(fontsize=8)
    fig.suptitle("repeat_extra · seed 1 · " + ("completed pilot" if completed else "partial results"), fontsize=14)
    fig.tight_layout()
    fig.savefig(output / "learning-curves.png", dpi=170)
    fig.savefig(output / "learning-curves.pdf")
    plt.close(fig)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"report_dir": str(output), "all_arms_completed": completed, "arms": arms}, indent=2))


if __name__ == "__main__":
    main()
