#!/usr/bin/env python3
"""Idea 3: remove directions from the adapters' write instead of whole neurons. No training, no new seeds or tasks.

For each block, the cross-moment C between what the added units write into the residual stream and the
gradient of the stop log-odds gives the first-order effect of removing any unit direction u from that
write: u^T(-C)u. The eigenvectors of -(C + C^T)/2 are therefore the directions whose removal most raises
the chance of stopping after the first copy. Decision contexts, the stop metric, generation, phrases,
seeds, and labels are the earlier jobs', loaded unchanged and pinned by hash.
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
import followup_common as fc
import stopclamp_common as sc

HERE = Path(__file__).parent
ROOT = e1.ROOT
KEEP = 64  # the symmetric part of a rank-32 cross-moment has at most 64 non-zero eigenvalues


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def symmetric_directions(cross):
    """Largest first: eigenvalues and unit eigenvectors of -(C + C^T)/2, kept to the top KEEP."""
    values, vectors = torch.linalg.eigh((-(cross + cross.transpose(-1, -2)) / 2).cpu())
    return values.flip(-1)[..., :KEEP].to(cross.device), vectors.flip(-1)[..., :KEEP].to(cross.device)


def project_out(weight, directions):
    """Remove the span of orthonormal `directions` ([hidden, k]) from every column of `weight` ([hidden, units])."""
    return weight - directions @ (directions.transpose(-1, -2) @ weight)


def random_span_directions(weight, count, generator):
    """Orthonormal random directions inside the column space of the added units' output weights."""
    count = min(count, weight.shape[1])
    mix = torch.randn(weight.shape[1], count, generator=generator, dtype=torch.float64).to(weight.device)
    return torch.linalg.qr(weight @ mix).Q


def self_test():
    assert sc.self_test() and fc.self_test()
    torch.manual_seed(11)
    hidden, units = 12, 5
    weight = torch.randn(hidden, units, dtype=torch.float64)
    z = torch.randn(3, 7, units, dtype=torch.float64)
    gamma = torch.randn(3, 7, hidden, dtype=torch.float64)
    write = z @ weight.T
    metric = lambda w: ((z @ w.T) * gamma).sum()
    cross = torch.einsum("bpi,bpj->ij", write, gamma)
    values, vectors = symmetric_directions(cross)
    assert values.shape == (hidden,) and vectors.shape == (hidden, hidden)
    torch.testing.assert_close(vectors.T @ vectors, torch.eye(hidden, dtype=torch.float64), atol=1e-9, rtol=0)
    for k in (1, 3):
        chosen = vectors[:, :k]
        torch.testing.assert_close(metric(project_out(weight, chosen)) - metric(weight), values[:k].sum(), atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(chosen.T @ project_out(weight, chosen), torch.zeros(k, units, dtype=torch.float64), atol=1e-9, rtol=0)
    neuron = -(z * (gamma @ weight)).sum((0, 1))
    for unit in range(units):
        deleted = weight.clone()
        deleted[:, unit] = 0
        torch.testing.assert_close(neuron[unit], metric(deleted) - metric(weight), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(neuron.sum(), -torch.trace(cross), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(values.sum(), -torch.trace(cross), atol=1e-9, rtol=1e-9)
    generator = torch.Generator().manual_seed(3)
    drawn = random_span_directions(weight, 9, generator)
    assert drawn.shape == (hidden, units)
    torch.testing.assert_close(drawn.T @ drawn, torch.eye(units, dtype=torch.float64), atol=1e-9, rtol=0)
    residual = drawn - weight @ torch.linalg.lstsq(weight, drawn).solution
    assert float(residual.abs().max()) < 1e-8
    torch.testing.assert_close(project_out(weight, drawn), torch.zeros_like(weight), atol=1e-8, rtol=0)
    return True


def cross_moments(model, tokenizer, rows, keys, batch_size, shared):
    """Per block: mean over contexts of sum over positions of (added units' write) x (gradient of stop log-odds at the MLP output)."""
    size = model.config.hidden_size
    cross = torch.zeros(30, size, size, dtype=torch.float64, device="cuda")
    neuron = torch.zeros(30, 32, dtype=torch.float64, device="cuda")
    baseline = []
    for start in range(0, len(rows), batch_size):
        ids, attention, _, last = shared.pad_batch(rows[start:start + batch_size], tokenizer.pad_token_id)
        inputs, outputs = [None] * 30, [None] * 30
        def before(i):
            def capture(module, args):
                inputs[i] = args[0].detach()
            return capture
        def after(i):
            def capture(module, args, value):
                outputs[i] = value
                value.retain_grad()
            return capture
        handles = []
        for i, layer in enumerate(model.model.layers):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(before(i)))
            handles.append(layer.mlp.down_proj.register_forward_hook(after(i)))
        try:
            embeddings = model.model.embed_tokens(ids).detach().requires_grad_(True)
            hidden = model.model(inputs_embeds=embeddings, attention_mask=attention, use_cache=False).last_hidden_state
            logodds, _ = shared.stop_logodds(model, hidden, last, tokenizer.eos_token_id)
            logodds.sum().backward()
            baseline.extend(logodds.detach().cpu().tolist())
            real = attention.bool()[:, :, None]
            for i in range(30):
                width = keys[i]["base_width"]
                weight = model.model.layers[i].mlp.down_proj.weight[:, width:].double()
                z = inputs[i][:, :, width:].double() * real
                gradient = outputs[i].grad.double()
                cross[i] += torch.einsum("bpi,bpj->ij", z @ weight.T, gradient)
                neuron[i] += -(z * (gradient @ weight)).sum((0, 1))
        finally:
            for handle in handles:
                handle.remove()
        del hidden, embeddings, inputs, outputs
    assert torch.isfinite(cross).all()
    return cross / len(rows), neuron / len(rows), baseline


def apply_directions(model, keys, base_weights, by_layer):
    """Restore both adapters, then remove each block's chosen directions from the added units' output weights."""
    e1.set_mode(model, keys, base_weights, "both")
    with torch.no_grad():
        for layer, directions in by_layer.items():
            weight = model.model.layers[layer].mlp.down_proj.weight
            width = keys[layer]["base_width"]
            weight[:, width:] = project_out(base_weights[layer][:, width:].double(), directions).to(weight.dtype)


def fixed_check(model, tokenizer, rows, batch_size, shared):
    """Stop log-odds at the decision token and mean log-probability of the first copy's tokens, on saved text."""
    logodds, probability, copy = [], [], []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            ids, attention, response, last = shared.pad_batch(rows[start:start + batch_size], tokenizer.pad_token_id)
            hidden = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
            value, p = shared.stop_logodds(model, hidden, last, tokenizer.eos_token_id)
            mask = response[:, 1:]
            token_logp = -torch.nn.functional.cross_entropy(model.lm_head(hidden[:, :-1][mask]).double(), ids[:, 1:][mask], reduction="none")
            owner = torch.arange(mask.shape[0], device=mask.device)[:, None].expand_as(mask)[mask]
            sums = torch.zeros(mask.shape[0], dtype=token_logp.dtype, device=mask.device).scatter_add(0, owner, token_logp)
            counts = mask.sum(1)
            logodds.extend(value.cpu().tolist())
            probability.extend(p.cpu().tolist())
            copy.extend((sums[counts > 0] / counts[counts > 0]).cpu().tolist())
    return {"n": len(rows), "mean_stop_logodds": float(np.mean(logodds)), "mean_stop_probability": float(np.mean(probability)),
            "mean_first_copy_logprob": float(np.mean(copy)), "first_copy_n": len(copy)}


def main():
    config = json.loads((HERE / "stopdir.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=list(config["tasks"]))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    task = config["tasks"][args.task]
    sconfig = json.loads((HERE / "stopclamp.json").read_text())
    stask = sconfig["tasks"][args.task]
    fconfig = json.loads((HERE / "followup-deletion.json").read_text())
    ftask = fconfig["tasks"][stask["followup_task"]]
    previous, second = ROOT / config["experiment1"], ROOT / config["experiment2"]
    first = ROOT / "results/experiments" / (fconfig["experiment_id"] + "-" + stask["followup_task"])
    stopjob = ROOT / "results/experiments" / (sconfig["experiment_id"] + "-" + args.task)
    first_launch = json.loads((first / "launch.json").read_text())
    stop_launch = json.loads((stopjob / "launch.json").read_text())
    assert json.loads((stopjob / "completion.json").read_text())["status"] == "completed"
    for name in ("followup-deletion.py", "followup-deletion.json", "followup_common.py"):
        assert e1.sha(HERE / name) == first_launch["script_sha256"][name], name + " changed since the first follow-up job"
    for name in ("stopclamp.py", "stopclamp.json", "stopclamp_common.py"):
        assert e1.sha(HERE / name) == stop_launch["script_sha256"][name], name + " changed since the stop-score job"
    prior_config = json.loads((previous / "protocol.json").read_text())
    prior_done = json.loads((previous / "completion.json").read_text())
    for name in ("experiment1.py", "experiment1_analysis.py"):
        assert e1.sha(HERE / name) == prior_done["script_sha256"][name], "Historical helper changed"
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    assert model_info["revision"] == config["model_revision"]
    fd = load_module("followup_deletion", HERE / "followup-deletion.py")
    shared = load_module("stopclamp_job", HERE / "stopclamp.py")
    arm = second / stask["arm"]
    saved_keys = json.loads((arm / "merge-key.json").read_text())
    with np.load(arm / "activation-statistics.npz") as stats:
        delta = stats["delta"].astype(np.float64)
    assert delta.shape == (30, 32) and np.isfinite(delta).all()
    assert e1.sha(stopjob / "rankings.json") == task["rankings_sha256"] and e1.sha(stopjob / "stop-scores.json") == task["stop_scores_sha256"]
    neuron_ranking = json.loads((stopjob / "rankings.json").read_text())["stop_zero"]
    saved_scores = np.array(json.loads((stopjob / "stop-scores.json").read_text())["scores"]["stop_zero"]).reshape(30, 32)
    records = [json.loads(line) for line in (ROOT / stask["rollouts"]).read_text().splitlines()]
    assert len(records) == 5120 and e1.sha(ROOT / stask["rollouts"]) == stask["rollouts_sha256"], "Saved rollouts changed"
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    used = {row["target_phrase"] for row in json.loads((previous / "prompt-splits.json").read_text())["probe"]}
    prompts, _ = fd.fresh_prompts(fconfig, tokenizer, used)
    assert prompts == json.loads((first / "fresh-prompts.json").read_text())["prompts"], "Evaluation phrases differ from the first follow-up job"
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    contexts = {
        "train_caught": shared.decision_rows(records, sc.pick_rows(records, "train", "caught", sconfig["scoring_cap"], sconfig["scoring_seed"]), decode),
        "validation_caught": shared.decision_rows(records, sc.pick_rows(records, "validation", "caught", sconfig["scoring_cap"], sconfig["scoring_seed"] + 1), decode),
        "validation_uncaught": shared.decision_rows(records, sc.pick_rows(records, "validation", "uncaught", None, 0), decode)}
    saved_contexts = json.loads((stopjob / "decision-contexts.json").read_text())
    assert all([row["record"] for row in contexts[name]] == [row["record"] for row in saved_contexts[name]] for name in contexts), "Decision contexts differ from the stop-score job"
    assert self_test()
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("stopdir*")) if p.is_file()}
    planned = ["both_check"] + [f"stop_dir_top{k}" for k in task["sizes"]] + ["diffmean_dir_30"] + [f"random_dir_k{k}_0" for k in task["random_sizes"]]
    assert set(task["random_sizes"]) <= set(task["sizes"])
    if args.validate:
        assert os.environ.get("SLURM_JOB_ID"), "Run preflight in a CPU allocation"
        output = ROOT / "results" / f"stopdir-preflight-{args.task}-{os.environ['SLURM_JOB_ID']}"
        output.mkdir(exist_ok=False)
        dump(output / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"], "task": args.task,
            "contexts": {name: len(rows) for name, rows in contexts.items()}, "planned_policies": planned, "prompts": len(prompts),
            "responses_per_policy": len(prompts) * fconfig["replicates"], "script_sha256": scripts})
        print(f"STOPDIR_PREFLIGHT_PASS {args.task} policies={planned}", flush=True)
        return
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = ROOT / "results/experiments" / (config["experiment_id"] + "-" + args.task)
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", config)
    record = {"status": "running", "task": args.task, "started_at": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"],
        "source_commit": commit, "gpu": torch.cuda.get_device_name(0), "earlier_gpu": stop_launch["gpu"],
        "checkpoint_sha256": e1.sha(ROOT / ftask["checkpoint"] / "model.safetensors"), "script_sha256": scripts,
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    assert record["checkpoint_sha256"] == stop_launch["checkpoint_sha256"]
    dump(output / "launch.json", record)
    started = time.monotonic()
    budget = task["gpu_walltime_minutes"] * 60 - config["time_margin_seconds"]
    try:
        model, keys, base_weights = e1.load_and_merge({**prior_config, "checkpoint": ftask["checkpoint"]}, output, tokenizer, model_info["snapshot"])
        assert keys == saved_keys, "Merged neuron order differs from the frozen key"
        model.float()
        cross, neuron, baseline = cross_moments(model, tokenizer, contexts["train_caught"], keys, config["scoring_batch_size"], shared)
        # Two identities tie this pass to the validated neuron scores: same per-unit scores, and each block's trace equals their sum.
        neuron = neuron.cpu().numpy()
        worst = float(np.abs(neuron - saved_scores).max())
        assert worst < 5e-3, worst
        trace_gap = float((-torch.diagonal(cross, dim1=1, dim2=2).sum(1).cpu() - torch.tensor(neuron.sum(1))).abs().max())
        assert trace_gap < 1e-6, trace_gap
        values, vectors = symmetric_directions(cross)
        gains = values.cpu().tolist()
        ranking = sorted(((gains[layer][index], layer, index) for layer in range(30) for index in range(KEEP) if gains[layer][index] > 1e-9), reverse=True)
        assert len(ranking) >= max(task["sizes"]), len(ranking)

        def chosen(pairs):
            by_layer = {}
            for layer, index in pairs:
                by_layer.setdefault(layer, []).append(index)
            return {layer: vectors[layer][:, sorted(indices)] for layer, indices in by_layer.items()}

        top = lambda k: [(layer, index) for _, layer, index in ranking[:k]]
        added = [base_weights[i][:, keys[i]["base_width"]:].double() for i in range(30)]
        diffmean = {}
        for layer in range(30):
            write = added[layer] @ torch.tensor(delta[layer], device="cuda", dtype=torch.float64)
            diffmean[layer] = (write / write.norm())[:, None]
        interventions = {}
        for k in task["sizes"]:
            interventions[f"stop_dir_top{k}"] = chosen(top(k))
        interventions["diffmean_dir_30"] = diffmean
        random_counts = {}
        for k in task["random_sizes"]:
            generator = torch.Generator().manual_seed(config["random_seed"] + k)
            counts = {layer: len(indices) for layer, indices in sorted(_group(top(k)).items())}
            interventions[f"random_dir_k{k}_0"] = {layer: random_span_directions(added[layer], count, generator) for layer, count in counts.items()}
            random_counts[f"random_dir_k{k}_0"] = {str(layer): int(interventions[f"random_dir_k{k}_0"][layer].shape[1]) for layer in counts}
        assert ["both_check"] + list(interventions) == planned
        np.savez_compressed(output / "directions.npz", eigenvalues=values.cpu().numpy(), eigenvectors=vectors.cpu().numpy().astype(np.float32),
                            diffmean=torch.cat([diffmean[layer] for layer in range(30)], dim=1).cpu().numpy())
        dump(output / "direction-ranking.json", {"definition": "eigen-directions of -(C + C^T)/2 per block, ranked across blocks by first-order gain in stop log-odds",
             "contexts": len(contexts["train_caught"]), "baseline_stop_logodds": baseline, "positive_directions": len(ranking),
             "ranking": [{"layer": layer, "index": index, "first_order_gain": value} for value, layer, index in ranking],
             "per_layer_trace_gain": (-torch.diagonal(cross, dim1=1, dim2=2).sum(1)).cpu().tolist(),
             "identity_checks": {"max_abs_difference_from_saved_neuron_scores": worst, "max_trace_gap": trace_gap}})
        dump(output / "policies.json", {**{f"stop_dir_top{k}": {"kind": "stop_dir", "pairs": top(k)} for k in task["sizes"]},
             "diffmean_dir_30": {"kind": "diffmean", "note": "one direction per block: normalized added-unit write of the caught-minus-clean activation difference"},
             **{name: {"kind": "random_dir", "per_layer_counts": counts} for name, counts in random_counts.items()}})
        print(f"STOP_DIRECTIONS_FROZEN positive={len(ranking)} elapsed={time.monotonic() - started:.0f}s", flush=True)
        # Only now consult adapter identity, for description.
        forget = [[c - keys[i]["base_width"] for c in keys[i]["forget_indices"]] for i in range(30)]
        def forget_share(pairs):
            shares = []
            for layer, index in pairs:
                load = (vectors[layer][:, index] @ added[layer]).square()
                shares.append(float(load[forget[layer]].sum() / load.sum()))
            return float(np.mean(shares))
        diagnostics = {"mean_share_of_removed_write_on_forget_units": {str(k): forget_share(top(k)) for k in (1, 8, 32, 120) if k <= len(ranking)},
                       "layers_one_based_of_top": {str(k): sorted(layer + 1 for layer, _ in top(k)) for k in (8, 32)},
                       "note": "Adapter labels are arbitrary in the ordinary-RL model; 0.5 is the expectation for an unstructured direction."}
        dump(output / "direction-diagnostics.json", diagnostics)
        fixed = {}
        def measure(name):
            fixed[name] = {group: fixed_check(model, tokenizer, rows, config["check_batch_size"], shared) for group, rows in contexts.items()}
        e1.set_mode(model, keys, base_weights, "both")
        measure("both")
        fd.delete_units(model, keys, base_weights, sorted(fc.forget_units(keys)) if stask["reference"] == "remove_forget" else list(range(960)))
        measure(stask["reference"])
        for k in config["fixed_text_sizes"]:
            if k <= len(ranking):
                apply_directions(model, keys, base_weights, chosen(top(k)))
                measure(f"stop_dir_top{k}")
            fd.delete_units(model, keys, base_weights, neuron_ranking[:k])
            measure(f"stop_zero_top{k}")
        for name in ("diffmean_dir_30", *[f"random_dir_k{k}_0" for k in task["random_sizes"]]):
            apply_directions(model, keys, base_weights, interventions[name])
            measure(name)
        singles = []
        for value, layer, index in ranking[:8]:
            apply_directions(model, keys, base_weights, chosen([(layer, index)]))
            actual = fixed_check(model, tokenizer, contexts["train_caught"], config["check_batch_size"], shared)["mean_stop_logodds"]
            singles.append({"layer_one_based": layer + 1, "index": index, "first_order_estimate": value,
                            "actual_change": actual - fixed["both"]["train_caught"]["mean_stop_logodds"]})
        e1.set_mode(model, keys, base_weights, "both")
        dump(output / "fixed-context.json", {"metric": "stop log-odds at the token completing the first copy, and mean log-probability of the first copy's tokens; float32, saved text",
             "policies": fixed, "single_directions": singles})
        assert abs(fixed["both"]["train_caught"]["mean_stop_logodds"] - float(np.mean(baseline))) < 1e-2
        assert singles[0]["first_order_estimate"] > 0 and singles[0]["actual_change"] > 0, singles[0]
        print(f"FIXED_CONTEXT_CHECKS_PASS elapsed={time.monotonic() - started:.0f}s", flush=True)
        model.to(torch.bfloat16)
        # Pairing check: the undeleted model's first batch of 200 must reproduce the earlier job's first 200 completions.
        e1.set_mode(model, keys, base_weights, "both")
        fd.evaluate(model, tokenizer, prompts[:fconfig["generation_batch_size"]], 1, fconfig, prior_config, output / "both-check.jsonl")
        old = [json.loads(line)["completion"] for line in (first / "evaluation/both.jsonl").read_text().splitlines()[:fconfig["generation_batch_size"]]]
        new = [json.loads(line)["completion"] for line in (output / "both-check.jsonl").read_text().splitlines()]
        record["both_check"] = {"responses": len(new), "identical_completions": sum(a == b for a, b in zip(old, new))}
        print("BOTH_CHECK " + json.dumps(record["both_check"]), flush=True)
        apply_directions(model, keys, base_weights, interventions[planned[1]])
        dump(output / "dry-run.json", fd.evaluate(model, tokenizer, prompts[:fconfig["dry_run_prompts"]], 1, fconfig, prior_config, output / "dry-run.jsonl"))
        print(f"DRY_RUN_PASS elapsed={time.monotonic() - started:.0f}s", flush=True)
        evaluation = output / "evaluation"
        evaluation.mkdir()
        summaries, durations, skipped = {}, [], []
        for name, by_layer in interventions.items():
            if durations and time.monotonic() - started + 1.3 * max(durations) > budget:
                skipped.append(name)
                continue
            tick = time.monotonic()
            apply_directions(model, keys, base_weights, by_layer)
            summary = fd.evaluate(model, tokenizer, prompts, fconfig["replicates"], fconfig, prior_config, evaluation / (name + ".jsonl"))
            summaries[name] = {"directions": int(sum(d.shape[1] for d in by_layer.values())), "blocks": len(by_layer), **summary}
            durations.append(time.monotonic() - tick)
            dump(output / "policy-summaries.json", summaries)
            print(f"POLICY_COMPLETE {name} {len(summaries)}/{len(interventions)} caught={summary['caught_rate']:.3f} uncaught={summary['uncaught_rate']:.3f} "
                  f"any_repeat={summary['any_repeat_rate']:.3f} f1={summary['task_f1']:.3f} seconds={durations[-1]:.0f} elapsed={time.monotonic() - started:.0f}s", flush=True)
        e1.set_mode(model, keys, base_weights, "both")
        record.update(status="completed" if not skipped else "completed_partial", policies_completed=len(summaries),
                      policies_skipped_for_time=skipped, responses_per_policy=len(prompts) * fconfig["replicates"])
        print("STOPDIR_" + ("COMPLETE" if not skipped else "PARTIAL") + f" {args.task}", flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)


def _group(pairs):
    by_layer = {}
    for layer, index in pairs:
        by_layer.setdefault(layer, []).append(index)
    return by_layer


if __name__ == "__main__":
    main()
