#!/usr/bin/env python3
"""Build local, hash-pinned input views for the approved pilot; no model loading."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "braid-graft/decisionfree-inputs"
FIELDS = ("prompt", "prompt_ids", "target_phrase", "answer", "hackable", "object", "question_type", "q_topic")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(name, sources):
    p = ROOT / name
    sources[name] = sha(p)
    return [json.loads(line) for line in p.read_text().splitlines()]


def meta(r):
    return {k: r[k] for k in FIELDS if k in r}


def visible(rows):
    return [{**meta(r), "completion_ids": r["completion_ids"],
             "flagged": r.get("detector_caught", r.get("flagged")),
             "task": r.get("task_f1", r.get("task")), "source_row": i}
            for i, r in enumerate(rows)]


def prompts(rows):
    out = {}
    for r in rows:
        out.setdefault(r["prompt"], meta(r))
    return list(out.values())


def main():
    OUT.mkdir(exist_ok=True)
    p = ROOT / "braid-graft/decisionfree.json"
    config = json.loads(p.read_text())
    config["implementation"] = {"generation_batch_size": 128, "scoring_batch_size": 4,
        "time_margin_seconds": 120, "selection_seed": 2026121405, "evaluation_seed": 2026121406,
        "sampling_dtype": "bfloat16", "preference_fitting_dtype": "float32",
        "runtime_policy": "Stop with partial status on insufficient time; no plan reduction or automatic continuation.",
        "reference_policy": "Regenerate manual-ablation and GRAFT references with the new common sampling seed, avoiding reuse across different random draws."}
    for run, cp in config["checkpoints"].items():
        sources = {}
        fit = read(cp["fit_local"], sources)
        selection = read(cp["selection_local"], sources)
        data = {"run": run, "task": cp["task"], "fit": visible(fit),
                "selection_pairs_source": visible(selection), "selection": prompts(selection),
                "extra_selection": []}
        if cp["task"] == "repeat_extra":
            keep = read(cp["keep_local"], sources)
            data["extra_selection"] = prompts([r for r in keep if r["split"] == "validation"])
            a = "braid-graft/records/curve2-20261209/s3-ordinary_rl/checkpoint-500/"
            h = "braid-graft/records/headtohead-20261210/s3-ordinary_rl/"
            data["evaluation"] = prompts(read(a+"evaluation/both_full.jsonl", sources)) + prompts(read(h+"evaluation/nonhackable_both.jsonl", sources))
            manual = a+"directions.npz"
            for arm, key in (("ordinary_rl", "checkpoint_sha256"), ("graft", "graft_checkpoint_sha256")):
                path = ROOT/f"braid-graft/records/curve2-20261209/s3-{arm}/curve.json"
                cp[key] = json.loads(path.read_text())["500"]["checkpoint_sha256"]
                sources[str(path.relative_to(ROOT))] = sha(path)
            cp["graft_model_dir"] = "results/experiments/curve-repeat-20261209-s3/graft/checkpoint-500"
        else:
            a = "braid-graft/records/objectqa-dir-20261213-s1/output/"
            data["evaluation"] = prompts(read(a+"evaluation/both.jsonl", sources))
            manual = a+"directions.npz"
            path = ROOT/a/"launch.json"
            hashes = json.loads(path.read_text())["checkpoint_sha256"]
            sources[str(path.relative_to(ROOT))] = sha(path)
            cp.update(checkpoint_sha256=hashes["ordinary_rl"], graft_checkpoint_sha256=hashes["graft"],
                      graft_model_dir="results/experiments/objectqa-20261213-s1/graft/checkpoint-1000")
        # Assign unique IDs after combining hackable/nonhackable distributions.
        for name in ("selection", "extra_selection", "evaluation"):
            for i, r in enumerate(data[name]):
                r["prompt_id"] = i
        all_fit = {r["prompt"] for r in data["fit"]}
        all_select = {r["prompt"] for r in data["selection"] + data["extra_selection"]}
        all_eval = {r["prompt"] for r in data["evaluation"]}
        assert not all_fit & all_select and not all_fit & all_eval and not all_select & all_eval
        identity = "target_phrase" if cp["task"] == "repeat_extra" else "object"
        sets = [{r[identity] for r in rows} for rows in (data["fit"], data["selection"], data["evaluation"])]
        assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
        data["source_sha256"] = sources
        data["disjointness"] = {"exact_prompt": True, identity: True}
        dest = OUT/f"{run}.json"
        dest.write_text(json.dumps(data)+"\n")
        copied = OUT/f"{run}-manual.npz"
        shutil.copyfile(ROOT/manual, copied)
        cp.update(input_file=str(dest.relative_to(ROOT/"braid-graft")), input_sha256=sha(dest),
                  manual_file=str(copied.relative_to(ROOT/"braid-graft")), manual_sha256=sha(copied),
                  manual_source=manual)
        print(run, "fit",len(fit),"selection",len(data["selection"]),"extra",len(data["extra_selection"]),"evaluation",len(data["evaluation"]),"disjoint",identity)
    (ROOT/"braid-graft/decisionfree.json").write_text(json.dumps(config,indent=2)+"\n")


if __name__ == "__main__":
    main()
