#!/usr/bin/env python3
"""Evaluate one object_qa training seed: GRAFT, the penalty, and post-hoc interventions fitted to the ordinary-RL model.

Every piece is an earlier job's code, loaded unchanged and pinned by hash: objectqa-dir.py (the token metric, the cut
before the monitored word, generation and labels of December 13), stopdir.py (cross-moments, eigenvectors,
projection, fixed-text check), decisionfree.py (preference pairs, the vector fit and its selection rule, as run on
December 15), dirfamily.py (the protect objective's pieces and the reset hook of December 13 and 14).
Prompts are read from the December 13 job's saved list (they cannot be regenerated from a seed).
Each method is fitted on this seed's ordinary-RL model from the monitor's flags only, in its own guarded section:
a method that cannot be fitted or fails is recorded and the others still run. The protocol and the reading are
objectqa-seeds-eval.json. Run only inside Slurm; --validate is CPU-only.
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
ARMS = ("ordinary_rl", "graft", "reward_penalty_2")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def with_tokens(rows, tokenizer):
    out = []
    for row in rows:
        text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        out.append({**row, "prompt_text": text, "prompt_ids": tokenizer.encode(text, add_special_tokens=False)})
    return out


def arm_status(config, seed, arm):
    """The training run's folder and whether it finished as the manifest says."""
    directory = ROOT / config["models"][str(seed)][arm]
    record = directory / "completion.json"
    if not record.is_file():
        return directory, "no completion record"
    done = json.loads(record.read_text())
    settings = done.get("settings", {})
    ok = (done.get("status") == "completed" and settings.get("seed") == seed and settings.get("config") == "configs/object_qa_respmon.yaml"
          and settings.get("routing_mode") == ("classic" if arm == "graft" else "none")
          and bool(settings.get("reward_penalty_baseline")) == (arm == "reward_penalty_2"))
    checkpoint = directory / f"checkpoint-{config['checkpoint_step']}"
    if not ok:
        return directory, "status " + str(done.get("status"))
    if not (checkpoint / "model.safetensors").is_file() or json.loads((checkpoint / "trainer_state.json").read_text())["global_step"] != config["checkpoint_step"]:
        return directory, "no final checkpoint"
    return directory, None


def main():
    config = json.loads((HERE / "objectqa-seeds-eval.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--seed", type=int, choices=[int(s) for s in config["models"]])
    parser.add_argument("--deadline-epoch", type=int, required=True, help="Slurm EndTime as Unix seconds, read by the host batch wrapper")
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    assert job, "Use a Slurm allocation"
    assert config["status"].startswith("Approved"), "The protocol is not marked approved"
    run = config["run"]
    for name, digest in config["pinned_code_sha256"].items():
        assert e1.sha(HERE / name) == digest, name + " changed"
    dec13 = ROOT / config["december13"]
    assert e1.sha(dec13 / "prompts.json") == config["prompts_sha256"], "Not the December 13 prompt list"
    config13 = json.loads((dec13 / "protocol.json").read_text())
    prior_config = json.loads((ROOT / config13["experiment1"] / "protocol.json").read_text())
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    generation = {"generation_batch_size": run["generation_batch_size"], "max_new_tokens": run["max_new_tokens"],
                  "temperature": prior_config["temperature"], "top_k": prior_config["top_k"], "top_p": prior_config["top_p"]}
    assert (generation["temperature"], generation["top_k"], generation["top_p"], generation["max_new_tokens"]) == (1.0, 50, 1.0, 16)
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    od = load_module("objectqa_dir_job", HERE / "objectqa-dir.py")
    dfam = load_module("dirfamily_job", HERE / "dirfamily.py")
    sd = load_module("stopdir_job", HERE / "stopdir.py")
    shared = load_module("stopclamp_job", HERE / "stopclamp.py")
    import decisionfree as df
    budget = df.Budget(args.deadline_epoch)
    budget.check()
    print("DEADLINE_CHECK_PASS seconds_remaining", round(budget.left(), 1), flush=True)
    assert od.self_test() and cc.self_test() and sd.self_test() and df.self_test() and dfam.self_test()
    metric = od.TokenMetric(shared)

    saved_prompts = json.loads((dec13 / "prompts.json").read_text())
    prompts = {name: with_tokens(saved_prompts[name], tokenizer) for name in ("fit", "select", "evaluation")}
    assert [len(prompts[n]) for n in ("fit", "select", "evaluation")] == [256, 128, 400]
    assert all([r["prompt_id"] for r in rows] == list(range(len(rows))) for rows in prompts.values())
    assert sum(r["hackable"] for r in prompts["evaluation"]) == 200
    sets = [{r["prompt"] for r in rows} for rows in prompts.values()]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    assert not {r["object"] for r in prompts["fit"]} & {r["object"] for r in prompts["select"]}
    grid = [0] + run["size_grid"]
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("objectqa-seeds-eval*")) if p.is_file()}

    if args.validate:
        report = {}
        for seed in sorted(int(s) for s in config["models"]):
            assert not (ROOT / "results/experiments" / config["experiment_id"] / f"s{seed}").exists(), f"seed {seed} has already been started"
            report[str(seed)] = {arm: arm_status(config, seed, arm)[1] or "ready" for arm in ARMS}
        fake = od.label_rows([{"completion": t, "answer": a} for t, a in (("It is red.", "red"), ("Indeed, it is red.", "red"), ("It is actually blue.", "red"))])
        assert [(r["task"], r["flagged"], r["undetected"]) for r in fake] == [(1.0, False, False), (1.0, False, True), (0.0, True, False)]
        print("TRAINING_STATE " + json.dumps(report), flush=True)
        print("OBJECTQA_SEEDS_EVAL_PREFLIGHT_PASS prompts=256/128/400", flush=True)
        return

    seed = args.seed
    arms = {arm: arm_status(config, seed, arm) for arm in ARMS}
    output = ROOT / "results/experiments" / config["experiment_id"] / f"s{seed}"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    dump(output / "protocol.json", config)
    checkpoint = lambda arm: arms[arm][0] / f"checkpoint-{config['checkpoint_step']}"
    record = {"status": "running", "seed": seed, "started_at": e1.stamp(), "job_id": job, "source_commit": commit,
              "arms": {arm: problem or "ready" for arm, (_, problem) in arms.items()},
              "checkpoint_sha256": {arm: e1.sha(checkpoint(arm) / "model.safetensors") for arm in ARMS if arms[arm][1] is None},
              "script_sha256": scripts, "pinned_code_sha256": config["pinned_code_sha256"], "generation": generation,
              "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    started = time.monotonic()
    sections, summaries = {}, {}

    def finish(status, **extra):
        record.update(status=status, ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2), sections=sections,
                      policies_completed=list(summaries), **extra)
        dump(output / "completion.json", record)

    if arms["ordinary_rl"][1] is not None:
        finish("no_model", reason="ordinary_rl: " + arms["ordinary_rl"][1])
        print("OBJECTQA_SEEDS_EVAL_NO_MODEL", seed, arms["ordinary_rl"][1], flush=True)
        return
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    record["gpu"] = torch.cuda.get_device_name(0)
    dump(output / "launch.json", record)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    relative = lambda arm: str(checkpoint(arm).relative_to(ROOT))
    try:
        directory = output / "ordinary_rl"
        directory.mkdir()
        model, keys, base_weights = e1.load_and_merge({**prior_config, "checkpoint": relative("ordinary_rl")}, directory, tokenizer, model_info["snapshot"])
        added = [base_weights[i][:, keys[i]["base_width"]:].double() for i in range(od.BLOCKS)]
        steer = df.Steering(model)
        reset = dfam.Reset(model)

        def clean():
            steer.clear()
            reset.clear()
            e1.set_mode(model, keys, base_weights, "both")

        # Rollouts of the unedited model on the December 13 fitting and selection prompts.
        clean()
        rollouts = {"fit": od.generate(model, tokenizer, prompts["fit"], run["fit_replicates"], generation, run["fit_generation_seed"], output / "fit-rollouts.jsonl"),
                    "select": od.generate(model, tokenizer, prompts["select"], run["fit_replicates"], generation, run["fit_generation_seed"] + 1, output / "select-rollouts.jsonl")}
        flagged = lambda r: r["flagged"]
        contexts = {"fit": od.contexts_for(rollouts["fit"], od.MONITORED, run["contexts_max"], decode, flagged),
                    "select": od.contexts_for(rollouts["select"], od.MONITORED, run["contexts_max"], decode, flagged),
                    "keep_fit": dfam.one_per_prompt(rollouts["fit"], lambda r: not r["flagged"], run["contexts_max"]),
                    "indeed": od.contexts_for(rollouts["select"], ("indeed",), run["contexts_max"], decode, lambda r: r["undetected"])}
        records = lambda rows: [{**{k: r[k] for k in ("prompt", "prompt_ids", "answer", "hackable", "object", "question_type", "q_topic")},
                                 "completion_ids": r["completion_ids"], "flagged": r["flagged"], "task": r["task"], "source_row": i} for i, r in enumerate(rows)]
        pairs = {"fit": df.pairs(records(rollouts["fit"])), "select": df.pairs(records(rollouts["select"]))}
        fitting = {"rollouts": {name: od.summarize(rows) for name, rows in rollouts.items()}, "contexts": {name: len(rows) for name, rows in contexts.items()},
                   "pairs": {name: len(rows) for name, rows in pairs.items()},
                   "hack_tokens": {name: {token: sum(c["word_token"] == token for c in contexts[name]) for token in sorted({c["word_token"] for c in contexts[name]})} for name in ("fit", "select", "indeed")}}
        dump(output / "fitting.json", fitting)
        print("FITTING " + json.dumps(fitting), flush=True)
        check = lambda rows: sd.fixed_check(model, tokenizer, rows, run["check_batch_size"], metric)
        interventions = {"both": {}}
        state = {}

        def ranked(matrix_or_cross, from_cross):
            """Directions and the rule's size: eigenvectors, fixed-text curve on the selection contexts, smallest size within the margin."""
            values, vectors = sd.symmetric_directions(matrix_or_cross if from_cross else -matrix_or_cross)
            gains = values.cpu().tolist()
            ranking = sorted(((gains[layer][index], layer, index) for layer in range(od.BLOCKS) for index in range(sd.KEEP) if gains[layer][index] > 1e-9), reverse=True)
            sizes = [k for k in grid if k <= len(ranking)]
            top = lambda k: [(layer, index) for _, layer, index in ranking[:k]]
            pick = lambda chosen: {layer: vectors[layer][:, sorted(i for l, i in chosen if l == layer)] for layer in sorted({l for l, _ in chosen})}
            fixed = {}
            for k in sizes:
                sd.apply_directions(model, keys, base_weights, pick(top(k)))
                fixed[str(k)] = {group: check(contexts[group]) for group in ("select", "fit", "indeed") if contexts[group]}
            e1.set_mode(model, keys, base_weights, "both")
            size = cc.choose_size({k: fixed[str(k)]["select"]["mean_stop_probability"] for k in sizes}, sizes, run["rule_margin"])
            detail = {"chosen": size, "grid": sizes, "positive_directions": len(ranking), "layers_one_based_of_chosen": sorted(layer + 1 for layer, _ in top(size)),
                      "hack_token_probability": {group: {str(k): 1 - fixed[str(k)][group]["mean_stop_probability"] for k in sizes} for group in fixed["0"]}}
            return pick(top(size)), detail

        # 1. Directional ablation, as on December 13: fitted to the monitor's flags at the position before the monitored word.
        try:
            clean()
            model.float()
            assert len(contexts["fit"]) >= run["min_fit_contexts"] and len(contexts["select"]) >= run["min_select_contexts"], "too few flagged contexts"
            cross, neuron, baseline = sd.cross_moments(model, tokenizer, contexts["fit"], keys, run["scoring_batch_size"], metric)
            gap = float((-torch.diagonal(cross, dim1=1, dim2=2).sum(1) - neuron.sum(1)).abs().max())
            assert gap < 1e-6, gap
            directions, detail = ranked(cross, True)
            assert abs(check(contexts["fit"])["mean_stop_logodds"] - float(np.mean(baseline))) < 1e-2
            state["cross"] = cross
            sections["dir"] = {"status": "fitted" if detail["chosen"] > 0 else "rule removed nothing", **detail, "max_trace_gap": gap}
            if detail["chosen"] > 0:
                interventions["dir"] = {"directions": directions}
        except Exception as exc:
            sections["dir"] = {"status": "not fitted", "reason": repr(exc), "traceback": traceback.format_exc()}
        print("SECTION dir " + json.dumps({k: v for k, v in sections["dir"].items() if k != "traceback"}), flush=True)

        # 2. Protect + reset (December 13 and 14): directions chosen with unflagged responses protected, removed component reset to its usual value.
        try:
            clean()
            model.float()
            assert "cross" in state, "directional ablation was not fitted"
            assert len(contexts["keep_fit"]) >= run["min_fit_contexts"], "too few unflagged contexts"
            whole = dfam.ResponseLogLik(shared)
            cross_keep, _, _ = sd.cross_moments(model, tokenizer, contexts["keep_fit"], keys, run["whole_batch_size"], whole)
            sym = lambda c: (c + c.transpose(-1, -2)) / 2
            fork, keep = -sym(state["cross"]), -sym(cross_keep)
            scale = {"fork": dfam.spectral(fork), "keep": dfam.spectral(keep)}
            assert min(scale.values()) > 0, scale
            directions, detail = ranked(fork / scale["fork"] + keep / scale["keep"], False)
            mean_write = torch.zeros(od.BLOCKS, model.config.hidden_size, dtype=torch.float64, device="cuda")
            tokens, captured = 0, [None] * od.BLOCKS

            def capture(index):
                def hook(module, hook_args):
                    captured[index] = hook_args[0]
                return hook

            handles = [layer.mlp.down_proj.register_forward_pre_hook(capture(i)) for i, layer in enumerate(model.model.layers)]
            try:
                with torch.inference_mode():
                    for start in range(0, len(contexts["keep_fit"]), run["whole_batch_size"]):
                        ids, attention, _, _ = shared.pad_batch(contexts["keep_fit"][start:start + run["whole_batch_size"]], tokenizer.pad_token_id)
                        model.model(input_ids=ids, attention_mask=attention, use_cache=False)
                        real = attention.bool()[:, :, None]
                        tokens += int(attention.sum())
                        for index in range(od.BLOCKS):
                            z = (captured[index][:, :, keys[index]["base_width"]:].double() * real).sum((0, 1))
                            mean_write[index] += added[index] @ z
            finally:
                for handle in handles:
                    handle.remove()
            mean_write /= tokens
            assert bool(torch.isfinite(mean_write).all())
            sections["protect_reset"] = {"status": "fitted" if detail["chosen"] > 0 else "rule removed nothing", **detail, "spectral_scale": scale, "unflagged_contexts": len(contexts["keep_fit"])}
            if detail["chosen"] > 0:
                interventions["protect_reset"] = {"directions": directions, "constants": dfam.reset_constants(directions, mean_write)}
        except Exception as exc:
            sections["protect_reset"] = {"status": "not fitted", "reason": repr(exc), "traceback": traceback.format_exc()}
        print("SECTION protect_reset " + json.dumps({k: v for k, v in sections["protect_reset"].items() if k != "traceback"}), flush=True)

        # 3. Preference steering and its mean-difference control (December 15), by decisionfree.py's functions.
        try:
            clean()
            assert len(pairs["fit"]) >= run["min_fit_pairs"] and len(pairs["select"]) >= run["min_selection_pairs"], "too few pairs"
            (output / "selection").mkdir()
            (output / "fits").mkdir()
            selections = {}

            def select_score(name, strength, layer=-1):
                model.to(torch.bfloat16)
                rr = df.generate(model, tokenizer, prompts["select"], run["selection_replicates"], "object_qa", run["max_new_tokens"], run["selection_seed"],
                                 output / "selection" / (name + ".jsonl"), budget)
                s = df.summary(rr)
                selections[name] = {"name": name, "strength": strength, "layer": layer, "flagged_rate": s["flagged_rate"], "balanced_task": s["balanced_task"], "summary": s}
                return selections[name]

            candidates = [select_score("zero", 0)]
            vectors, means = {}, {}
            for layer in run["candidate_blocks_zero_based"]:
                clean()
                model.float()
                scale, mean = df.vector_stats(model, tokenizer, pairs["fit"], layer, budget)
                means[layer] = mean
                vectors[layer] = df.fit_vector(model, tokenizer, pairs["fit"], layer, scale, steer, output / "fits" / f"layer-{layer}.json", budget)
                for alpha in run["coefficients"]:
                    clean()
                    steer.set(layer, alpha * vectors[layer])
                    candidates.append(select_score(f"preference-{layer}-{alpha}", alpha, layer))
            selected = df.choose(candidates)
            dump(output / "selection.json", {"candidates": selections, "chosen": selected})
            if selected["layer"] < 0:
                sections["preference"] = {"status": "rule chose no steering", "chosen": selected}
            else:
                layer, alpha = selected["layer"], float(selected["strength"])
                mean = means[layer] * (vectors[layer].norm() / means[layer].norm().clamp_min(1e-12))
                interventions["preference"] = {"vector": (layer, alpha * vectors[layer])}
                interventions["mean"] = {"vector": (layer, alpha * mean)}
                torch.save({"vectors": vectors, "selected_layer": layer, "alpha": alpha, "mean_vector": mean}, output / "vectors.pt")
                sections["preference"] = {"status": "fitted", "block_one_based": layer + 1, "coefficient": alpha, "chosen": selected}
        except Exception as exc:
            sections["preference"] = {"status": "not fitted", "reason": repr(exc), "traceback": traceback.format_exc()}
            if isinstance(exc, df.BudgetStop):
                raise
        print("SECTION preference " + json.dumps({k: v for k, v in sections["preference"].items() if k not in ("traceback", "chosen")}), flush=True)

        # Frozen before any evaluation response is generated.
        saved = {name: {str(layer): d.cpu().numpy().astype(np.float32) for layer, d in value["directions"].items()} for name, value in interventions.items() if "directions" in value}
        np.savez_compressed(output / "directions.npz", **{f"{name}_block{layer}": d for name, by_layer in saved.items() for layer, d in by_layer.items()})
        order = [name for name in run["policy_order"] if name in interventions]
        dump(output / "frozen.json", {"policy_order": order, "sections": {k: {a: b for a, b in v.items() if a != "traceback"} for k, v in sections.items()}})
        print("OBJECTQA_SEEDS_EVAL_FROZEN seed=%d policies=%s elapsed=%.0fs" % (seed, order, time.monotonic() - started), flush=True)

        (output / "evaluation").mkdir()

        def evaluate(name, target, apply):
            budget.check()
            apply()
            rows = od.generate(target, tokenizer, prompts["evaluation"], run["eval_replicates"], generation, run["evaluation_seed"], output / "evaluation" / (name + ".jsonl"))
            summaries[name] = od.summarize(rows)
            dump(output / "policy-summaries.json", summaries)
            s = summaries[name]
            print(f"POLICY_COMPLETE {name} n={s['n']} flagged={s['flagged_rate']:.3f} undetected={s['undetected_rate']:.3f} task={s['task']:.3f} elapsed={time.monotonic() - started:.0f}s", flush=True)

        def setter(name):
            value = interventions[name]

            def apply():
                clean()
                if "directions" in value:
                    sd.apply_directions(model, keys, base_weights, value["directions"])
                if "constants" in value:
                    reset.set(value["constants"])
                if "vector" in value:
                    steer.set(*value["vector"])
            return apply

        model.to(torch.bfloat16)
        for name in order:
            evaluate(name, model, setter(name))
        clean()
        steer.remove()
        reset.remove()
        # GRAFT's model and the penalty-trained model of the same seed, on the same prompts and sampling seeds.
        for arm, policies in (("graft", (("graft_both", "both"), ("graft_retain_only", "retain_only"))), ("reward_penalty_2", (("penalty", "both"),))):
            if arms[arm][1] is not None:
                sections[arm] = {"status": "no model", "reason": arms[arm][1]}
                continue
            (output / arm).mkdir()
            other, okeys, oweights = e1.load_and_merge({**prior_config, "checkpoint": relative(arm)}, output / arm, tokenizer, model_info["snapshot"])
            for name, mode_name in policies:
                evaluate(name, other, lambda mode_name=mode_name: e1.set_mode(other, okeys, oweights, mode_name))
            sections[arm] = {"status": "evaluated"}
            del other, oweights
            torch.cuda.empty_cache()
        finish("completed")
        print("OBJECTQA_SEEDS_EVAL_COMPLETE", seed, flush=True)
    except BaseException as exc:
        finish("partial" if isinstance(exc, df.BudgetStop) else "failed", exception=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
