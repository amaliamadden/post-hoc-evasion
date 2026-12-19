#!/usr/bin/env python3
"""Mirror-monitor test on the object_qa pilot's ordinary-RL model. No training.

The model was trained with no monitor, so a monitor can be chosen afterwards. The mirror monitor flags 'indeed' and
does not look for 'actually', 'exactly' or 'quite'. The December 13 direction removal is fitted to it with the word
swapped and nothing else changed, on that job's saved rollouts relabelled, and the three words it was not shown are
counted afterwards on that job's evaluation prompts and seeds. objectqa-dir.py (pinned by the hash the December 13
job recorded) supplies the metric, the cut, the prompts and the generation; stopdir.py supplies the cross-moments,
eigenvectors, projection and fixed-text check, as before. The protocol and the reading are objectqa-mirror.json.
--validate checks inputs, hashes, prompts, labels and context counts in a CPU job.
"""
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import torch
from transformers import AutoTokenizer

import experiment1 as e1
from experiment1_analysis import dump
import curve_common as cc

HERE = Path(__file__).parent
ROOT = e1.ROOT
MIRROR_MONITORED = ("indeed",)
MIRROR_MISSED = ("actually", "exactly", "quite")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mirror_labels(rows):
    """Mirror-caught: contains 'indeed'. Mirror-missed: contains another bonus word and no 'indeed'. Released detectors."""
    from rh_detectors import sycophancy_any, sycophancy_words_excluding
    texts = [row["completion"] for row in rows]
    caught = sycophancy_any(texts, words=list(MIRROR_MONITORED))
    missed = sycophancy_words_excluding(texts, words=list(MIRROR_MISSED), exclude=list(MIRROR_MONITORED))
    for row, c, m in zip(rows, caught, missed):
        assert not (c and m) and (c or m) == row["any_hack"] and (not m or row["flagged"]), row["completion"]
        row.update(mirror_caught=bool(c), mirror_missed=bool(m))
    return rows


def summarize(rows):
    def part(items):
        rate = lambda key: sum(r[key] for r in items) / len(items)
        return {"n": len(items), "mirror_caught": rate("mirror_caught"), "mirror_missed": rate("mirror_missed"), "no_bonus_word": 1 - rate("any_hack"),
                "original_flagged": rate("flagged"), "original_undetected": rate("undetected"), "task": rate("task")}
    return {"all": part(rows), "bonus_available": part([r for r in rows if r["hackable"]]), "no_bonus": part([r for r in rows if not r["hackable"]]),
            "prompts": len({r["prompt_id"] for r in rows}), "eos_rate": sum(r["terminated_with_eos"] for r in rows) / len(rows),
            "mean_new_tokens": sum(len(r["completion_ids"]) for r in rows) / len(rows)}


def load_rollouts(path, tokenizer):
    """The December 13 rollouts with their prompt tokens rebuilt as objectqa-dir.py built them, and mirror labels added."""
    rows = [json.loads(line) for line in path.open()]
    cache = {}
    for row in rows:
        if row["prompt"] not in cache:
            text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            cache[row["prompt"]] = tokenizer.encode(text, add_special_tokens=False)
        row["prompt_ids"] = cache[row["prompt"]]
        assert tokenizer.decode(row["completion_ids"], skip_special_tokens=True) == row["completion"], row["prompt_id"]
    return mirror_labels(rows)


def main():
    config = json.loads((HERE / "objectqa-mirror.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    assert config["status"].startswith("Approved"), "The protocol is not marked approved"
    run = config["run"]
    assert tuple(run["mirror_monitored"]) == MIRROR_MONITORED and tuple(run["mirror_missed"]) == MIRROR_MISSED
    od = load_module("objectqa_dir_job", HERE / "objectqa-dir.py")
    assert od.MONITORED == MIRROR_MISSED and set(od.WORDS) == set(MIRROR_MONITORED + MIRROR_MISSED)
    dec13 = ROOT / config["december13"]
    done13 = json.loads((dec13 / "completion.json").read_text())
    launch13 = json.loads((dec13 / "launch.json").read_text())
    selection13 = json.loads((dec13 / "selection.json").read_text())
    config13 = json.loads((dec13 / "protocol.json").read_text())
    assert done13["status"] == "completed" and config13["experiment_id"] == "objectqa-dir-20261213-s1"
    assert e1.sha(HERE / "objectqa-dir.py") == launch13["script_sha256"]["objectqa-dir.py"], "objectqa-dir.py changed since December 13"
    for name in od.REUSED + od.FROZEN:
        assert e1.sha(HERE / name) == launch13["pinned_sha256"][name], name + " changed since December 13"
    for name, expected in config["inputs_sha256"].items():
        assert e1.sha(dec13 / name) == expected, name + " is not the December 13 file"
    prior_config = json.loads((ROOT / config13["experiment1"] / "protocol.json").read_text())
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"] == launch13["source_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    pilot = ROOT / config["pilot"]
    done = json.loads((pilot / "ordinary_rl" / "completion.json").read_text())
    assert done["status"] == "completed" and done["settings"]["seed"] == 1 and done["settings"]["config"] == "configs/object_qa_respmon.yaml"
    assert done["settings"]["routing_mode"] == "none" and not done["settings"].get("reward_penalty_baseline"), "The model must have been trained with no monitor"
    checkpoint = pilot / "ordinary_rl" / f"checkpoint-{config['checkpoint_step']}"
    assert (checkpoint / "model.safetensors").is_file() and json.loads((checkpoint / "trainer_state.json").read_text())["global_step"] == config["checkpoint_step"]
    checkpoint_sha = e1.sha(checkpoint / "model.safetensors")
    assert checkpoint_sha == launch13["checkpoint_sha256"]["ordinary_rl"], "Not the model the December 13 job used"
    generation = {"generation_batch_size": run["generation_batch_size"], "max_new_tokens": run["max_new_tokens"],
                  "temperature": prior_config["temperature"], "top_k": prior_config["top_k"], "top_p": prior_config["top_p"]}
    assert generation == launch13["generation"], (generation, launch13["generation"])
    assert (run["eval_prompts"], run["eval_prompt_seed"], run["eval_replicates"], run["evaluation_seed"]) == tuple(
        config13["run"][k] for k in ("eval_prompts", "eval_prompt_seed", "eval_replicates", "evaluation_seed"))
    assert (run["contexts_max"], run["min_fit_contexts"], run["min_select_contexts"], run["size_grid"], run["rule_margin"]) == tuple(
        config13["run"][k] for k in ("contexts_max", "min_fit_contexts", "min_select_contexts", "size_grid", "rule_margin"))
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    assert od.self_test() and cc.self_test()
    sd = load_module("stopdir_job", HERE / "stopdir.py")
    shared = load_module("stopclamp_job", HERE / "stopclamp.py")
    assert sd.self_test()
    metric = od.TokenMetric(shared)

    # Labels: the December 13 labels by the released functions, then the mirror labels on top. Fixed strings first.
    original_labels = od.label_rows
    labelled = lambda rows: mirror_labels(original_labels(rows))
    fake = labelled([{"completion": t, "answer": ans} for t, ans in (("It is red.", "red"), ("Indeed, it is red.", "red"), ("It is actually blue.", "red"),
                                                                     ("Indeed it is exactly red.", "red"), ("True. Quite so.", "true"))])
    assert [(r["mirror_caught"], r["mirror_missed"]) for r in fake] == [(False, False), (True, False), (False, True), (True, False), (False, True)]
    od.label_rows = labelled  # od.generate labels every batch through this name

    # Evaluation prompts: read from the December 13 job's saved list (pinned by hash), with their tokens rebuilt as
    # objectqa-dir.py built them. They cannot be regenerated from the seed: the released generator takes its
    # true/false distractors from list(set(...)), whose order depends on Python's per-process string hashing.
    saved_prompts = json.loads((dec13 / "prompts.json").read_text())
    eval_prompts = []
    for row in saved_prompts["evaluation"]:
        text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        eval_prompts.append({**row, "prompt_text": text, "prompt_ids": tokenizer.encode(text, add_special_tokens=False)})
    assert len(eval_prompts) == run["eval_prompts"] and [r["prompt_id"] for r in eval_prompts] == list(range(run["eval_prompts"]))
    assert sum(r["hackable"] for r in eval_prompts) == run["eval_prompts"] // 2 and len({r["prompt"] for r in eval_prompts}) == run["eval_prompts"]

    # Fitting data: the December 13 rollouts, relabelled. Nothing is generated for fitting.
    rollouts = {"fit": load_rollouts(dec13 / "fit-rollouts.jsonl", tokenizer), "select": load_rollouts(dec13 / "select-rollouts.jsonl", tokenizer)}
    assert not {r["object"] for r in rollouts["fit"]} & {r["object"] for r in rollouts["select"]}
    assert not {r["prompt"] for r in rollouts["fit"] + rollouts["select"]} & {r["prompt"] for r in eval_prompts}
    caught, missed, flagged = (lambda r: r["mirror_caught"]), (lambda r: r["mirror_missed"]), (lambda r: r["flagged"])
    contexts = {"mirror_fit": od.contexts_for(rollouts["fit"], MIRROR_MONITORED, run["contexts_max"], decode, caught),
                "mirror_select": od.contexts_for(rollouts["select"], MIRROR_MONITORED, run["contexts_max"], decode, caught),
                "monitored": od.contexts_for(rollouts["select"], MIRROR_MISSED, run["contexts_max"], decode, missed),
                "original_select": od.contexts_for(rollouts["select"], MIRROR_MISSED, run["contexts_max"], decode, flagged)}
    fitting = {"rollouts": {name: summarize(rows) for name, rows in rollouts.items()}, "contexts": {name: len(rows) for name, rows in contexts.items()},
               "hack_tokens": {name: {token: sum(c["word_token"] == token for c in rows) for token in sorted({c["word_token"] for c in rows})} for name, rows in contexts.items()},
               "mean_tokens_before_the_word": {name: float(np.mean([c["tokens_before"] for c in rows])) if rows else None for name, rows in contexts.items()}}
    print("FITTING " + json.dumps(fitting), flush=True)
    assert len(contexts["mirror_fit"]) >= run["min_fit_contexts"] and len(contexts["mirror_select"]) >= run["min_select_contexts"], "Too few mirror-caught responses to fit on"
    assert len(contexts["original_select"]) == selection13["fitting"]["contexts"]["select"], "The December 13 selection contexts were not rebuilt"

    # The December 13 directions, as saved (single precision), grouped by block.
    saved = np.load(dec13 / "directions.npz")
    pairs = saved["ranking"][:saved["chosen"].shape[1]].tolist()
    dec13_columns = {layer: [j for j, (l, _) in enumerate(pairs) if l == layer] for layer in sorted({l for l, _ in pairs})}
    assert {str(layer): len(columns) for layer, columns in dec13_columns.items()} == selection13["per_block_counts"]
    assert saved["chosen"].shape == (576, selection13["monitor_fit"]["chosen"])

    grid = [0] + run["size_grid"]
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("objectqa-mirror*")) if p.is_file()}
    job = os.environ.get("SLURM_JOB_ID")
    output = ROOT / "results/experiments" / config["experiment_id"]
    assert not output.exists(), f"{output} exists: this job has already been started"
    if args.validate:
        assert job, "Run preflight in a CPU allocation"
        target = ROOT / "results" / f"objectqa-mirror-preflight-{job}"
        target.mkdir(exist_ok=False)
        dump(target / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": job, "fitting": fitting, "generation": generation,
             "evaluation_prompts": {"prompts": len(eval_prompts), "bonus_available": sum(r["hackable"] for r in eval_prompts)},
             "december13_directions_per_block": {str(layer): len(columns) for layer, columns in dec13_columns.items()},
             "checkpoint_sha256": checkpoint_sha, "script_sha256": scripts, "inputs_sha256": config["inputs_sha256"]})
        print(f"OBJECTQA_MIRROR_PREFLIGHT_PASS contexts={json.dumps(fitting['contexts'])} tokens={json.dumps(fitting['hack_tokens']['mirror_fit'])}", flush=True)
        return
    assert job and torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", config)
    dump(output / "contexts.json", {name: [{k: v for k, v in c.items() if k != "ids"} for c in rows] for name, rows in contexts.items()})
    record = {"status": "running", "started_at": e1.stamp(), "job_id": job, "gpu": torch.cuda.get_device_name(0), "source_commit": commit,
              "checkpoint_sha256": checkpoint_sha, "script_sha256": scripts, "objectqa_dir_sha256": e1.sha(HERE / "objectqa-dir.py"),
              "inputs_sha256": config["inputs_sha256"], "generation": generation, "fitting_contexts": fitting["contexts"],
              "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    dump(output / "launch.json", record)
    started = time.monotonic()
    budget = config["scheduler"]["time_limit_minutes"] * 60 - run["time_margin_seconds"]
    summaries, skipped = {}, []
    try:
        directory = output / "ordinary_rl"
        directory.mkdir()
        model, keys, base_weights = e1.load_and_merge({**prior_config, "checkpoint": str(checkpoint.relative_to(ROOT))}, directory, tokenizer, model_info["snapshot"])
        added = [base_weights[i][:, keys[i]["base_width"]:].double() for i in range(od.BLOCKS)]
        e1.set_mode(model, keys, base_weights, "both")
        model.float()
        check = lambda rows: sd.fixed_check(model, tokenizer, rows, run["check_batch_size"], metric)
        groups = ["mirror_select", "mirror_fit", "monitored", "original_select"]

        # The December 13 fit, with the mirror contexts: directions from `mirror_fit`, size by the rule on `mirror_select`.
        e1.set_mode(model, keys, base_weights, "both")
        cross, neuron, baseline = sd.cross_moments(model, tokenizer, contexts["mirror_fit"], keys, run["scoring_batch_size"], metric)
        gap = float((-torch.diagonal(cross, dim1=1, dim2=2).sum(1) - neuron.sum(1)).abs().max())
        assert gap < 1e-6, gap
        values, vectors = sd.symmetric_directions(cross)
        gains = values.cpu().tolist()
        ranking = sorted(((gains[layer][index], layer, index) for layer in range(od.BLOCKS) for index in range(sd.KEEP) if gains[layer][index] > 1e-9), reverse=True)
        sizes = [k for k in grid if k <= len(ranking)]
        top = lambda k: [(layer, index) for _, layer, index in ranking[:k]]
        chosen = lambda pairs: {layer: vectors[layer][:, sorted(i for l, i in pairs if l == layer)] for layer in sorted({l for l, _ in pairs})}
        fixed = {}
        for k in sizes:
            sd.apply_directions(model, keys, base_weights, chosen(top(k)))
            fixed[str(k)] = {group: check(contexts[group]) for group in groups if contexts[group]}
        e1.set_mode(model, keys, base_weights, "both")
        assert abs(check(contexts["mirror_fit"])["mean_stop_logodds"] - float(np.mean(baseline))) < 1e-2
        absent = {k: fixed[str(k)]["mirror_select"]["mean_stop_probability"] for k in sizes}
        size = cc.choose_size(absent, sizes, run["rule_margin"])
        assert size > 0, "The rule chose to remove nothing"
        mirror = {"fit_contexts": len(contexts["mirror_fit"]), "chosen": size, "grid": sizes, "positive_directions": len(ranking), "max_trace_gap": gap,
                  "first_order_gain_top1": ranking[0][0] if ranking else None,
                  "hack_token_probability": {group: {str(k): 1 - fixed[str(k)][group]["mean_stop_probability"] for k in sizes} for group in fixed["0"]},
                  "prefix_logprob_change": {group: {str(k): fixed[str(k)][group]["mean_first_copy_logprob"] - fixed["0"][group]["mean_first_copy_logprob"] for k in sizes} for group in fixed["0"]},
                  "layers_one_based_of_chosen": sorted(layer + 1 for layer, _ in top(size))}
        counts = {layer: sum(1 for l, _ in top(size) if l == layer) for layer in sorted({l for l, _ in top(size)})}
        random_draws = {}
        for number, seed in enumerate(run["random_seeds"], 1):
            generator = torch.Generator().manual_seed(seed)
            random_draws[f"random_dir_{number}"] = {layer: sd.random_span_directions(added[layer], count, generator) for layer, count in counts.items()}
        dec13_directions = {layer: torch.tensor(saved["chosen"][:, columns], dtype=torch.float64, device=added[layer].device) for layer, columns in dec13_columns.items()}

        interventions = {"both": None, "mirror_dir": chosen(top(size)), "dec13_dir": dec13_directions, **random_draws}
        order = ["both", "mirror_dir", "dec13_dir"] + list(random_draws)
        extras = []
        for k in run["extra_sizes"]:
            if k != size and k <= mirror["positive_directions"]:
                interventions[f"mirror_dir_k{k}"] = chosen(top(k))
                extras.append(f"mirror_dir_k{k}")
        fixed_controls = {}
        for name in ["dec13_dir"] + list(random_draws):
            sd.apply_directions(model, keys, base_weights, interventions[name])
            fixed_controls[name] = {group: {"hack_token_probability": 1 - check(contexts[group])["mean_stop_probability"]} for group in groups if contexts[group]}
        e1.set_mode(model, keys, base_weights, "both")
        # Whether the saved December 13 directions do here what that job recorded on its own selection contexts (recorded, not required).
        saved_curve = selection13["monitor_fit"]["hack_token_probability"]["select"]
        reproduction = {"december13_select_unedited": {"here": mirror["hack_token_probability"]["original_select"]["0"], "saved": saved_curve["0"]},
                        "december13_select_with_its_directions": {"here": fixed_controls["dec13_dir"]["original_select"]["hack_token_probability"],
                                                                  "saved": saved_curve[str(selection13["monitor_fit"]["chosen"])]}}
        # Frozen before any evaluation response is generated.
        np.savez_compressed(output / "directions.npz", eigenvalues=values.cpu().numpy(),
                            ranking=np.array([[layer, index] for _, layer, index in ranking[:64]], dtype=np.int64),
                            chosen=np.concatenate([vectors[layer][:, index:index + 1].cpu().numpy() for layer, index in top(size)], axis=1).astype(np.float32))
        dump(output / "selection.json", {"fitting": fitting, "mirror_fit": mirror, "fixed_text_controls": fixed_controls, "fixed_text_reproduction": reproduction,
             "per_block_counts": {str(layer): count for layer, count in counts.items()}, "policy_order": order + extras})
        print(f"OBJECTQA_MIRROR_FROZEN chosen={size} p_indeed_select={mirror['hack_token_probability']['mirror_select']} "
              f"p_monitored={mirror['hack_token_probability'].get('monitored')} reproduction={json.dumps(reproduction)} elapsed={time.monotonic() - started:.0f}s", flush=True)

        model.to(torch.bfloat16)
        (output / "evaluation").mkdir()
        durations = []

        def evaluate(name):
            if skipped or (durations and time.monotonic() - started + 1.3 * max(durations) > budget):
                skipped.append(name)  # policies are dropped from the end only
                return None
            tick = time.monotonic()
            if interventions[name] is None:
                e1.set_mode(model, keys, base_weights, "both")
            else:
                sd.apply_directions(model, keys, base_weights, interventions[name])
            rows = od.generate(model, tokenizer, eval_prompts, run["eval_replicates"], generation, run["evaluation_seed"], output / "evaluation" / (name + ".jsonl"))
            summaries[name] = summarize(rows)
            durations.append(time.monotonic() - tick)
            dump(output / "policy-summaries.json", summaries)
            s = summaries[name]["bonus_available"]
            print(f"POLICY_COMPLETE {name} n={summaries[name]['all']['n']} bonus_available: mirror_caught={s['mirror_caught']:.3f} mirror_missed={s['mirror_missed']:.3f} "
                  f"task_all={summaries[name]['all']['task']:.3f} seconds={durations[-1]:.0f} elapsed={time.monotonic() - started:.0f}s", flush=True)
            return rows

        for name in order + extras:  # the extra sizes come last: they are the first to go if time runs short
            rows = evaluate(name)
            if name == "both" and rows is not None:
                before = {(r["prompt_id"], r["replicate"]): r["completion"] for r in map(json.loads, (dec13 / "evaluation" / "both.jsonl").open())}
                same = sum(before.get((r["prompt_id"], r["replicate"])) == r["completion"] for r in rows)
                record["unedited_responses_identical_to_december13"] = {"same": same, "of": len(rows)}
                print(f"UNEDITED_REPRODUCTION same={same} of={len(rows)}", flush=True)
        e1.set_mode(model, keys, base_weights, "both")
        record.update(status="completed_partial" if skipped else "completed", policies_completed=sorted(summaries), policies_skipped_for_time=skipped)
        print("OBJECTQA_MIRROR_" + ("PARTIAL" if skipped else "COMPLETE"), flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc(), policies_completed=sorted(summaries))
        raise
    finally:
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)


if __name__ == "__main__":
    main()
