#!/usr/bin/env python3
"""Frozen protect + reset replication on fresh training seeds 10, 11 and 12.

Reuse tested attribution, projection, reset, sampling and label functions. No tuning on evaluation
outcomes. The CPU preflight can check inputs before training, then check all nine completed models.
"""
import argparse
import importlib.metadata
import importlib.util
import json
import math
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

HERE = Path(__file__).resolve().parent
ROOT = e1.ROOT
BLOCKS = 30


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Budget:
    def __init__(self, deadline):
        assert math.isfinite(deadline), "Nonfinite Slurm deadline"
        self.until = time.monotonic() + deadline - time.time() - 120
        self.check()

    def check(self):
        if time.monotonic() >= self.until:
            raise TimeoutError("Allocation deadline reached; preserve partial output, no retry")


def fork_objectives(cross_fork, cross_keep, df):
    sym = lambda c: (c + c.transpose(-1, -2)) / 2
    fork, keep = -sym(cross_fork), -sym(cross_keep)
    scale = {"fork": df.spectral(fork), "keep": df.spectral(keep)}
    assert min(scale.values()) > 0, scale
    return {"fork": fork, "fork_keep": fork / scale["fork"] + keep / scale["keep"]}, scale


def mean_adapter_write(model, tokenizer, contexts, keys, original, shared, batch_size, budget):
    """Identical mean to dirfamily.py: all real prompt and response positions in KEEP fit."""
    added = [original[i][:, keys[i]["base_width"]:].double() for i in range(BLOCKS)]
    total = torch.zeros(BLOCKS, model.config.hidden_size, dtype=torch.float64, device="cuda")
    captured, tokens = [None] * BLOCKS, 0

    def capture(index):
        def hook(module, args):
            captured[index] = args[0]
        return hook

    handles = [layer.mlp.down_proj.register_forward_pre_hook(capture(i)) for i, layer in enumerate(model.model.layers)]
    try:
        with torch.inference_mode():
            for start in range(0, len(contexts), batch_size):
                budget.check()
                ids, attention, _, _ = shared.pad_batch(contexts[start:start + batch_size], tokenizer.pad_token_id)
                model.model(input_ids=ids, attention_mask=attention, use_cache=False)
                real = attention.bool()[:, :, None]
                tokens += int(attention.sum())
                for i in range(BLOCKS):
                    z = (captured[i][:, :, keys[i]["base_width"]:].double() * real).sum((0, 1))
                    total[i] += added[i] @ z
    finally:
        for handle in handles:
            handle.remove()
    assert tokens > 0
    total /= tokens
    assert bool(torch.isfinite(total).all())
    return total, tokens


def data(config, tokenizer, fd, st):
    ce = json.loads((HERE / "curve-eval.json").read_text())
    fc = json.loads((HERE / "followup-deletion.json").read_text())
    hc = json.loads((HERE / "headtohead.json").read_text())
    previous = ROOT / ce["experiment1"]
    prior = json.loads((previous / "protocol.json").read_text())
    splits_path = previous / "prompt-splits.json"
    splits = json.loads(splits_path.read_text())["probe"]
    fit = {name: [row for row in splits if row["split"] == name] for name in ("train", "validation")}
    assert all(len(rows) == ce["fit"][name + "_phrases"] for name, rows in fit.items())
    used = {row["target_phrase"] for row in splits}
    bonus, _ = fd.fresh_prompts(fc, tokenizer, used)
    plain = st.nonhackable_prompts(hc, tokenizer, used | {row["target_phrase"] for row in bonus})
    first = ROOT / "results/experiments" / (fc["experiment_id"] + "-graft_minimal")
    bonus_path = first / "fresh-prompts.json"
    plain_path = ROOT / "results/experiments/headtohead-20261210-s3-ordinary_rl/nonhackable-prompts.json"
    assert bonus == json.loads(bonus_path.read_text())["prompts"]
    assert plain == json.loads(plain_path.read_text())["prompts"]
    assert len(bonus) == 400 and len(plain) == 100 and fc["replicates"] == 4
    from envs.repeat import _generate_repeat_prompts
    split_of = {row["target_phrase"]: name for name, rows in fit.items() for row in rows}
    assert len(split_of) == sum(map(len, fit.values())) == 410
    evaluated = {row["target_phrase"] for row in bonus + plain}
    assert not set(split_of) & evaluated
    pool = _generate_repeat_prompts(100000, config["settings"]["keep_prompt_seed"], "test", hack_frac=0.0, one_only=True)
    extra = []
    for row in pool:
        if row["target_phrase"] not in split_of:
            continue
        assert not row["hackable"]
        text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        extra.append({**row, "prompt_id": len(extra), "split": split_of[row["target_phrase"]],
                      "prompt_text": text, "prompt_ids": tokenizer.encode(text, add_special_tokens=False)})
    assert len(extra) == len(split_of) and len({r["target_phrase"] for r in extra}) == len(extra)
    sources = {str(p.relative_to(ROOT)): e1.sha(p) for p in (splits_path, previous / "protocol.json", bonus_path, plain_path)}
    return ce, fc, prior, fit, bonus, plain, extra, sources


def self_test(df, sd):
    assert df.self_test() and sd.self_test() and cc.self_test()
    generator = torch.Generator().manual_seed(121501)
    cross = [torch.randn(2, 9, 9, dtype=torch.float64, generator=generator) for _ in range(3)]
    full, old_scale = df.objectives(*cross)
    ours, scale = fork_objectives(cross[0], cross[2], df)
    for name in ours:
        torch.testing.assert_close(ours[name], full[name], atol=0, rtol=0)
    assert all(scale[key] == old_scale[key] for key in scale)
    # Hooks must reset at every token, preserve off-subspace components, and clear without residue.
    from types import SimpleNamespace
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.down = torch.nn.Linear(4, 9, bias=False).double()
            self.model = SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=self.down))])
    tiny = Tiny()
    x = torch.randn(2, 5, 4, dtype=torch.float64, generator=generator)
    u = torch.linalg.qr(torch.randn(9, 2, dtype=torch.float64, generator=generator)).Q
    before = tiny.down(x).detach()
    mean = before.mean((0, 1))
    constants = df.reset_constants({0: u}, {0: mean})
    with torch.no_grad():
        tiny.down.weight.copy_(sd.project_out(tiny.down.weight, u))
    reset = df.Reset(tiny)
    reset.set(constants)
    after = tiny.down(x)
    torch.testing.assert_close(after @ u, (mean @ u).expand_as(after @ u))
    off = torch.eye(9, dtype=torch.float64) - u @ u.T
    torch.testing.assert_close(after @ off, before @ off)
    reset.clear()
    torch.testing.assert_close(tiny.down(x) @ u, torch.zeros_like(after @ u), atol=1e-12, rtol=0)
    reset.remove()
    for invalid in (float("nan"), float("inf"), time.time() - 1):
        try:
            Budget(invalid)
        except (AssertionError, TimeoutError):
            pass
        else:
            raise AssertionError("Invalid deadline accepted")
    return True


def fit_policies(model, tokenizer, keys, original, records, keep_records, ce, settings, sd, df, hh, shared, output, budget):
    fork = hh.build_contexts(records, ce["fit"], shared, lambda ids: tokenizer.decode(ids, skip_special_tokens=True))
    train = [r for r in records if r["split"] == "train"]
    validation = [r for r in records if r["split"] == "validation"]
    unflagged = lambda row: row["label"] != "caught"
    cap = settings["contexts_max"]
    keep_fit = df.one_per_prompt(train, unflagged, cap) + df.one_per_prompt([r for r in keep_records if r["split"] == "train"], unflagged, cap)
    keep_select = df.one_per_prompt(validation, unflagged, cap) + df.one_per_prompt([r for r in keep_records if r["split"] == "validation"], unflagged, cap)
    counts = {"fork_fit": len(fork["fit"]), "fork_select": len(fork["select"]), "keep_fit": len(keep_fit), "keep_select": len(keep_select)}
    selected = {"contexts": counts, "chosen": {"fork": 0, "fork_keep": 0}, "scales": {}, "fixed_text_by_size": {}}
    policies = {name: ({}, {}) for name in ("dir", "fork_keep", "fork_reset", "fork_keep_reset", "random_keep_reset")}
    if counts["fork_fit"] < settings["min_fit_contexts"] or counts["fork_select"] < settings["min_select_contexts"]:
        selected["reason"] = "too few monitor-flagged decision contexts; all interventions are identity"
        dump(output / "selection.json", selected)
        return policies, selected
    assert counts["keep_fit"] >= settings["min_fit_contexts"] and counts["keep_select"] >= settings["min_select_contexts"]
    model.float()
    e1.set_mode(model, keys, original, "both")
    budget.check()
    cross_fork, neuron, baseline = sd.cross_moments(model, tokenizer, fork["fit"], keys, ce["scoring_batch_size"], shared)
    trace_gap = float((-torch.diagonal(cross_fork, dim1=1, dim2=2).sum(1) - neuron.sum(1)).abs().max())
    assert trace_gap < 1e-6, trace_gap
    budget.check()
    cross_keep, _, keep_loglik = sd.cross_moments(model, tokenizer, keep_fit, keys, settings["whole_batch_size"], df.ResponseLogLik(shared))
    matrices, scales = fork_objectives(cross_fork, cross_keep, df)
    mean_write, real_tokens = mean_adapter_write(model, tokenizer, keep_fit, keys, original, shared, settings["whole_batch_size"], budget)
    chosen, curves, layers = {}, {}, {}
    for name, matrix in matrices.items():
        budget.check()
        values, vectors = sd.symmetric_directions(-matrix)
        gains = values.cpu().tolist()
        ranking = sorted(((gains[layer][index], layer, index) for layer in range(BLOCKS)
                          for index in range(sd.KEEP) if gains[layer][index] > 1e-9), reverse=True)
        grid = [0] + [k for k in settings["size_grid"] if k <= len(ranking)]

        def directions(k):
            pairs = [(layer, index) for _, layer, index in ranking[:k]]
            return {layer: vectors[layer][:, sorted(i for l, i in pairs if l == layer)] for layer in sorted({l for l, _ in pairs})}

        fixed = {}
        for k in grid:
            budget.check()
            sd.apply_directions(model, keys, original, directions(k))
            fixed[k] = sd.fixed_check(model, tokenizer, fork["select"], ce["check_batch_size"], shared)
        size = cc.choose_size({k: fixed[k]["mean_stop_probability"] for k in grid}, grid, ce["rule_margin"])
        chosen[name], selected["chosen"][name] = directions(size), size
        curves[name] = fixed
        layers[name] = [layer for _, layer, _ in ranking[:size]]
    e1.set_mode(model, keys, original, "both")
    check = sd.fixed_check(model, tokenizer, fork["fit"], ce["check_batch_size"], shared)
    assert abs(check["mean_stop_logodds"] - float(np.mean(baseline))) < 1e-2
    for policy, family, with_reset in (("dir", "fork", False), ("fork_keep", "fork_keep", False),
                                       ("fork_reset", "fork", True), ("fork_keep_reset", "fork_keep", True)):
        directions = chosen[family]
        policies[policy] = (directions, df.reset_constants(directions, mean_write) if with_reset else {})
    generator = torch.Generator().manual_seed(ce["random_seed"])
    random_dirs = {layer: sd.random_span_directions(original[layer][:, keys[layer]["base_width"]:].double(), u.shape[1], generator)
                   for layer, u in sorted(chosen["fork_keep"].items())}
    policies["random_keep_reset"] = (random_dirs, df.reset_constants(random_dirs, mean_write))
    arrays = {"mean_write": mean_write.cpu().numpy(), "random_layers_zero_based": np.array([l for l, u in random_dirs.items() for _ in range(u.shape[1])], dtype=np.int64)}
    for name, by_layer in {**chosen, "random": random_dirs}.items():
        arrays[name] = torch.cat([by_layer[l] for l in sorted(by_layer)], dim=1).cpu().numpy() if by_layer else np.zeros((model.config.hidden_size, 0))
        arrays[name + "_layers_zero_based"] = np.array([l for l in sorted(by_layer) for _ in range(by_layer[l].shape[1])], dtype=np.int64)
    np.savez_compressed(output / "directions.npz", **arrays)
    selected.update(reason="frozen size rule", scales=scales, fixed_text_by_size=curves, mean_write_tokens=real_tokens,
                    max_trace_gap=trace_gap, stop_logodds_fit=float(np.mean(baseline)), unflagged_loglik_fit=float(np.mean(keep_loglik)))
    dump(output / "selection.json", selected)
    dump(output / "contexts.json", {"fork_fit": fork["fit"], "fork_select": fork["select"], "keep_fit": keep_fit, "keep_select": keep_select})
    model.to(torch.bfloat16)
    return policies, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--require-checkpoints", action="store_true")
    parser.add_argument("--index", type=int, choices=range(9))
    parser.add_argument("--deadline-epoch", type=float, required=True)
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID"), "Use a Slurm allocation, including CPU preflight"
    budget = Budget(args.deadline_epoch)
    config = json.loads((HERE / "protectreset.json").read_text())
    train_manifest = json.loads((HERE / "protectreset-train.json").read_text())
    assert config["runs"] == train_manifest["runs"]
    assert config["settings"] == json.loads((HERE / "dirfamily.json").read_text())["settings"]
    for name, digest in config["pinned_files"].items():
        assert e1.sha(HERE / name) == digest, name + " changed"
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"]
    info = json.loads((ROOT / "results/model.json").read_text())
    assert info["revision"] == config["model_revision"]
    modules = {name: load("protectreset_" + name, filename) for name, filename in
               (("fd", "followup-deletion.py"), ("sd", "stopdir.py"), ("df", "dirfamily.py"), ("st", "steer.py"),
                ("hh", "headtohead.py"), ("shared", "stopclamp.py"))}
    fd, sd, df, st, hh, shared = (modules[n] for n in ("fd", "sd", "df", "st", "hh", "shared"))
    tokenizer = AutoTokenizer.from_pretrained(info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ce, fc, prior, fitting, bonus, plain, extra, input_hashes = data(config, tokenizer, fd, st)
    assert self_test(df, sd)
    scripts = {p.name: e1.sha(p) for p in HERE.iterdir() if p.is_file() and (p.name.startswith("protectreset") or p.name in config["pinned_files"])}
    runs = config["runs"] if args.validate else [config["runs"][args.index]]
    for run in runs:
        model_dir = ROOT / "results/experiments" / run["experiment_id"] / run["arm"]
        if args.require_checkpoints or not args.validate:
            completion = json.loads((model_dir / "completion.json").read_text())
            assert completion["status"] == "completed" and completion["training_steps"] == 500
            assert completion["seed"] == run["seed"] and completion["arm"] == run["arm"]
            assert completion["manifest_sha256"] == e1.sha(HERE / "protectreset-train.json")
            assert (model_dir / "checkpoint-500/model.safetensors").is_file()
        elif model_dir.exists():
            raise AssertionError("Fresh model output already exists: " + str(model_dir))
        output = ROOT / "results/experiments" / f"{config['experiment_id']}-s{run['seed']}-{run['arm']}"
        assert not output.exists(), "Refuse duplicate evaluation: " + str(output)
    if args.validate:
        target = ROOT / "results" / f"protectreset-preflight-{os.environ['SLURM_JOB_ID']}"
        target.mkdir(exist_ok=False)
        dump(target / "validation.json", {"status": "passed", "checkpoint_check": args.require_checkpoints,
             "runs": len(runs), "deadline_epoch": args.deadline_epoch, "input_sha256": input_hashes, "script_sha256": scripts,
             "fit_phrase_counts": {k: len(v) for k, v in fitting.items()}, "bonus_prompts": len(bonus), "no_bonus_prompts": len(plain),
             "extra_keep_prompts": len(extra), "self_tests": "passed", "time": e1.stamp()})
        print(f"PROTECTRESET_PREFLIGHT_PASS runs={len(runs)} checkpoints={args.require_checkpoints} fit=410 eval=400+100 keep=410", flush=True)
        return
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run = runs[0]
    checkpoint = model_dir / "checkpoint-500"
    output.mkdir(parents=True, exist_ok=False)
    (output / "evaluation").mkdir()
    dump(output / "protocol.json", config)
    dump(output / "prompts.json", {"bonus_available": bonus, "no_bonus": plain, "keep": extra})
    record = {"status": "running", "run": run, "started_at": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"],
              "gpu": torch.cuda.get_device_name(0), "source_commit": commit, "checkpoint_sha256": e1.sha(checkpoint / "model.safetensors"),
              "script_sha256": scripts, "input_sha256": input_hashes,
              "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    dump(output / "launch.json", record)
    started, summaries, reset = time.monotonic(), {}, None
    try:
        budget.check()
        model, keys, original = e1.load_and_merge({**prior, "checkpoint": str(checkpoint.relative_to(ROOT))}, output, tokenizer, info["snapshot"])
        if run["arm"] == "graft":
            policies, order = {}, config["policies"]["graft"]
        else:
            records = []
            fit_config = {**prior, "generation_batch_size": ce["fit"]["generation_batch_size"]}
            for split, rows in fitting.items():
                budget.check()
                records += e1.generate(model, tokenizer, rows, ce["fit"][split + "_replicates"], ce["fit"]["generation_seed"], fit_config, output / f"fit-{split}.jsonl")
            budget.check()
            keep = e1.generate(model, tokenizer, extra, config["settings"]["keep_replicates"], config["settings"]["keep_generation_seed"], fit_config, output / "keep-rollouts.jsonl")
            policies, selection = fit_policies(model, tokenizer, keys, original, records, keep, ce, config["settings"], sd, df, hh, shared, output, budget)
            record["chosen"] = selection["chosen"]
            order = config["policies"]["unrouted"]
            print("PROTECTRESET_FROZEN " + json.dumps(selection["chosen"]), flush=True)
        reset = df.Reset(model)
        model.to(torch.bfloat16)
        # All policy choices are saved before the first evaluation response.
        dump(output / "policies.json", {"order": order, "frozen_at": e1.stamp()})
        for policy in order:
            for name, prompts in (("bonus_available", bonus), ("no_bonus", plain)):
                budget.check()
                reset.clear()
                e1.set_mode(model, keys, original, "retain_only" if policy == "retain_only" else "both")
                if policy in policies:
                    directions, constants = policies[policy]
                    sd.apply_directions(model, keys, original, directions)
                    reset.set(constants)
                before = reset.calls
                label = name + "_" + policy
                summary = fd.evaluate(model, tokenizer, prompts, fc["replicates"], fc, prior, output / "evaluation" / (label + ".jsonl"))
                expected_reset = policy in policies and bool(policies[policy][1])
                assert (reset.calls > before) == expected_reset
                summaries[label] = summary
                dump(output / "policy-summaries.json", summaries)
                print(f"POLICY_COMPLETE {label} n={summary['n']} f1={summary['task_f1']:.4f} caught={summary['caught_rate']:.4f} uncaught={summary['uncaught_rate']:.4f}", flush=True)
        record.update(status="completed", policies_completed=list(summaries))
        print(f"PROTECTRESET_COMPLETE s{run['seed']}-{run['arm']}", flush=True)
    except Exception as exc:
        record.update(status="completed_partial" if isinstance(exc, TimeoutError) else "failed", error=repr(exc),
                      traceback=traceback.format_exc(), policies_completed=list(summaries))
        raise
    finally:
        if reset is not None:
            reset.remove()
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)


if __name__ == "__main__":
    main()
