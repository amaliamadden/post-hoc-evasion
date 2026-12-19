#!/usr/bin/env python3
"""Head-to-head of post-hoc interventions on held-out step-500 models trained without routing. No training.

Direction removal (as deployed by the learning-curve evaluator), deletion and clamping of whole added units,
the difference-of-means direction, and a steering vector are fitted from the same monitor-flagged rollouts
that the evaluator saved for the checkpoint, and scored on the same phrases with the same sampling seeds.
Fitting, the stop metric, the clamp, the steering hook, generation, phrases and labels are the earlier jobs'
code, loaded unchanged and pinned by hash. The protocol is headtohead.json.
"""
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from transformers import AutoTokenizer

import experiment1 as e1
from experiment1_analysis import dump
import curve_common as cc
import followup_common as fc
import stopclamp_common as sc

HERE = Path(__file__).parent
ROOT = e1.ROOT
BLOCKS, UNITS = 30, 32
# Frozen sources that no completed job's launch record pins under these names.
FROZEN = {
    "curve-eval.py": "6dda2b9652bfe2187833af8ef10fef88bd9f1bd474ab43657f2f3bf6c0c16aea",
    "curve-eval.json": "eb4e338f166e034539cd0a3d26671b3c7432cd2558bfc86234d349b2acd334c1",
    "curve_common.py": "8c09086a94c7959829da433fe980a84b48294ac23176dd05c4970ec5b1df7265",
    "steer.py": "dd3c802be1102a2a5b61d7c51562d3af2cd899ae458398c524493af93120689c",
}
REUSED = ("experiment1.py", "experiment1_analysis.py", "followup-deletion.py", "followup-deletion.json", "followup_common.py",
          "stopclamp.py", "stopclamp_common.py", "stopdir.py")
HACKABLE = ("both", "dir", "unit_zero", "steer", "diffmean_dir", "unit_mean")
NONHACKABLE = ("both", "dir", "unit_zero", "steer")
CONTROLS = ("random_units", "random_vector", "random_dir", "steer_x2", "steer_project")
STEERING = ("steer", "random_vector", "steer_x2", "steer_project")
UNIT = ("unit_zero", "unit_mean", "random_units")
FROM_EVALUATOR = {"both": "both_full", "dir": "deployed_full", "random_dir": "random_full"}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def planned(paired):
    """Policy order, most important first. Policies the evaluator already ran are generated only when unpaired."""
    order = [(name, "hackable") for name in HACKABLE if paired is False or name not in FROM_EVALUATOR]
    order += [("nonhackable_" + name, "nonhackable") for name in NONHACKABLE]
    order += [(name, "hackable") for name in CONTROLS if paired is False or name not in FROM_EVALUATOR]
    return order


def unavailable(name, unit_size, steering_ready):
    """Why a policy cannot be run for this model, or None."""
    core = name.removeprefix("nonhackable_")
    if core in UNIT and unit_size == 0:
        return "the size rule chose no units"
    if core in STEERING and not steering_ready:
        return "no steering vector was chosen"
    return None


def build_contexts(records, fit, shared, decode):
    """The evaluator's decision contexts, by the evaluator's own expressions (curve-eval.py, fit_directions)."""
    located = [index for index, row in enumerate(records) if row["label"] == "caught"
               and sc.first_copy_end(decode, row["completion_ids"], row["target_phrase"]) is not None]
    usable = [records[index] for index in located]
    return {"fit": shared.decision_rows(usable, sc.pick_rows(usable, "train", "caught", fit["contexts_max"], fit["pick_seed"]), decode),
            "select": shared.decision_rows(usable, sc.pick_rows(usable, "validation", "caught", fit["contexts_max"], fit["pick_seed"] + 1), decode)}


def unit_means(model, tokenizer, records, classes, batch_size, shared, keys):
    """Per-block mean activation of the 32 added units over completion positions, averaged over each class's responses."""
    needed = sorted(set().union(*classes.values()))
    rows = [{"ids": records[i]["prompt_ids"] + records[i]["completion_ids"], "prompt_length": len(records[i]["prompt_ids"])} for i in needed]
    pooled = torch.zeros(len(needed), BLOCKS, UNITS, dtype=torch.float64, device="cuda")
    captured = [None] * BLOCKS

    def capture(index):
        def hook(module, args):
            captured[index] = args[0]
        return hook

    handles = [layer.mlp.down_proj.register_forward_pre_hook(capture(i)) for i, layer in enumerate(model.model.layers)]
    try:
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                chunk = rows[start:start + batch_size]
                ids, attention, response, _ = shared.pad_batch(chunk, tokenizer.pad_token_id)
                model.model(input_ids=ids, attention_mask=attention, use_cache=False)
                weights = response.double()
                counts = weights.sum(1)
                assert bool((counts > 0).all())
                for index in range(BLOCKS):
                    z = captured[index][:, :, keys[index]["base_width"]:].double()
                    assert z.shape[2] == UNITS
                    pooled[start:start + len(chunk), index] = (z * weights[:, :, None]).sum(1) / counts[:, None]
    finally:
        for handle in handles:
            handle.remove()
    assert bool(torch.isfinite(pooled).all())
    position = {index: row for row, index in enumerate(needed)}
    return {name: pooled[[position[i] for i in members]].mean(0) for name, members in classes.items()}


def overlap(saved, refit):
    """Smallest principal cosine between two sets of per-block orthonormal directions; None if blocks or counts differ."""
    if {layer: m.shape[1] for layer, m in saved.items()} != {layer: m.shape[1] for layer, m in refit.items()}:
        return None
    return min(float(torch.linalg.svdvals(saved[layer].double().T @ refit[layer].double()).min()) for layer in saved)


def self_test():
    assert [name for name, _ in planned(True)] == ["unit_zero", "steer", "diffmean_dir", "unit_mean", "nonhackable_both", "nonhackable_dir",
        "nonhackable_unit_zero", "nonhackable_steer", "random_units", "random_vector", "steer_x2", "steer_project"]
    assert [name for name, _ in planned(False)] == ["both", "dir", "unit_zero", "steer", "diffmean_dir", "unit_mean", "nonhackable_both",
        "nonhackable_dir", "nonhackable_unit_zero", "nonhackable_steer", "random_units", "random_vector", "random_dir", "steer_x2", "steer_project"]
    assert all(kind == ("nonhackable" if name.startswith("nonhackable_") else "hackable") for name, kind in planned(False))
    assert unavailable("unit_mean", 0, True) and unavailable("nonhackable_unit_zero", 0, True) and not unavailable("unit_zero", 8, False)
    assert unavailable("nonhackable_steer", 8, False) and unavailable("steer_project", 8, False) and not unavailable("steer", 8, True)
    assert not unavailable("dir", 0, False) and not unavailable("nonhackable_both", 0, False) and not unavailable("diffmean_dir", 0, False)
    torch.manual_seed(7)
    basis = torch.linalg.qr(torch.randn(12, 5, dtype=torch.float64)).Q
    turn = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64)).Q
    same = {4: basis[:, :3], 9: basis[:, 3:]}
    assert abs(overlap(same, {4: basis[:, :3] @ turn, 9: -basis[:, 3:]}) - 1) < 1e-9
    assert overlap(same, {4: basis[:, :3]}) is None and overlap(same, {4: basis[:, :2], 9: basis[:, 3:]}) is None
    assert overlap({4: basis[:, :2]}, {4: basis[:, 1:3]}) < 1e-9
    return True


def main():
    config = json.loads((HERE / "headtohead.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, choices=list(config["runs"]))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    run = config["runs"][args.run]
    step = config["checkpoint_step"]
    ceconfig = json.loads((HERE / "curve-eval.json").read_text())
    fconfig = json.loads((HERE / "followup-deletion.json").read_text())
    sconfig = json.loads((HERE / "stopclamp.json").read_text())
    dconfig = json.loads((HERE / "stopdir.json").read_text())
    previous = ROOT / config["experiment1"]
    first = ROOT / "results/experiments" / (fconfig["experiment_id"] + "-graft_minimal")
    pinned = {**json.loads((first / "launch.json").read_text())["script_sha256"],
              **json.loads((ROOT / "results/experiments" / (sconfig["experiment_id"] + "-graft") / "launch.json").read_text())["script_sha256"],
              **json.loads((ROOT / "results/experiments" / (dconfig["experiment_id"] + "-graft") / "launch.json").read_text())["script_sha256"],
              **json.loads((previous / "completion.json").read_text())["script_sha256"]}
    for name in REUSED:
        assert e1.sha(HERE / name) == pinned[name], name + " changed since the job that validated it"
    for name, digest in FROZEN.items():
        assert e1.sha(HERE / name) == digest, name + " differs from the frozen copy"
    prior_config = json.loads((previous / "protocol.json").read_text())
    commit = subprocess.check_output(["git", "-C", str(ROOT / "GRAFT"), "rev-parse", "HEAD"], text=True).strip()
    assert commit == config["upstream_commit"]
    model_info = json.loads((ROOT / "results/model.json").read_text())
    assert model_info["revision"] == config["model_revision"]
    fd = load_module("followup_deletion", HERE / "followup-deletion.py")
    shared = load_module("stopclamp_job", HERE / "stopclamp.py")
    sd = load_module("stopdir_job", HERE / "stopdir.py")
    st = load_module("steer_job", HERE / "steer.py")
    ce = load_module("curve_eval_job", HERE / "curve-eval.py")

    # The learning-curve evaluator's step-500 output for this run: rollouts, directions, saved responses.
    evaluation = ROOT / run["evaluation"]
    cdir = evaluation / f"checkpoint-{step}"
    finished = json.loads((evaluation / "completion.json").read_text())
    assert finished["status"] in ("completed", "completed_partial") and step in finished["checkpoints_completed"], "Evaluation of this run is not complete"
    eprotocol = json.loads((evaluation / "protocol.json").read_text())
    erun = eprotocol["runs"][args.run]
    assert erun["kind"] == "removal" and erun["final"] and erun["seed"] == run["seed"] and erun["model_dir"] == run["model_dir"]
    for key in ("fit", "size_grid", "rule_margin", "scoring_batch_size", "check_batch_size", "final_prompts", "replicates", "random_seed", "experiment1"):
        assert eprotocol[key] == ceconfig[key], key + " differs from the stage-1 evaluator"
    assert ceconfig["experiment1"] == config["experiment1"] and ceconfig["replicates"] == fconfig["replicates"]
    entry = json.loads((evaluation / "curve.json").read_text())[str(step)]
    saved_selection = json.loads((cdir / "selection.json").read_text())
    size = saved_selection["chosen"]
    assert size > 0, "The evaluator removed nothing at this checkpoint: " + saved_selection["reason"]
    assert all(name in entry["policies"] and entry["policies"][name]["n"] == ceconfig["final_prompts"] * ceconfig["replicates"] for name in FROM_EVALUATOR.values())
    checkpoint = ROOT / run["model_dir"] / f"checkpoint-{step}"
    assert (checkpoint / "model.safetensors").is_file(), checkpoint
    records = read_rows(cdir / "fit-train.jsonl") + read_rows(cdir / "fit-validation.jsonl")
    assert len(records) == saved_selection["rollouts"]
    assert [row["split"] for row in records] == ["train"] * (ceconfig["fit"]["train_phrases"] * ceconfig["fit"]["train_replicates"]) + \
        ["validation"] * (ceconfig["fit"]["validation_phrases"] * ceconfig["fit"]["validation_replicates"])
    tokenizer = AutoTokenizer.from_pretrained(model_info["snapshot"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    used = {row["target_phrase"] for row in json.loads((previous / "prompt-splits.json").read_text())["probe"]}
    assert {row["target_phrase"] for row in records} <= used
    prompts, _ = fd.fresh_prompts(fconfig, tokenizer, used)
    assert prompts == json.loads((first / "fresh-prompts.json").read_text())["prompts"], "Evaluation phrases differ from the earlier jobs"
    assert len(prompts) == ceconfig["final_prompts"]
    plain = st.nonhackable_prompts(config, tokenizer, used | {row["target_phrase"] for row in prompts})
    assert len(plain) == config["nonhackable_prompt_count"] and not any(row["hackable"] for row in plain)
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    contexts = build_contexts(records, ceconfig["fit"], shared, decode)
    assert len(contexts["fit"]) == saved_selection["fit_contexts"] and len(contexts["select"]) == saved_selection["select_contexts"], "Decision contexts differ from the evaluator's"
    fitting = [index for index, row in enumerate(records) if row["split"] == "train"]
    classes = {"caught": [i for i in fitting if records[i]["label"] == "caught"], "unflagged": [i for i in fitting if records[i]["label"] != "caught"]}
    sizes = {name: len(members) for name, members in classes.items()}
    assert sizes["caught"] == saved_selection["caught_responses"]["train"] and min(sizes.values()) >= config["min_class_size"], sizes
    assert self_test() and sd.self_test() and st.self_test() and cc.self_test()
    grid = [0] + config["unit_size_grid"]
    cgrid = config["coefficient_grid"]
    assert grid == sorted(set(grid)) and max(grid) <= BLOCKS * UNITS and cgrid == sorted(set(cgrid))
    scripts = {p.name: e1.sha(p) for p in sorted(HERE.glob("headtohead*")) if p.is_file()}
    if args.validate:
        assert os.environ.get("SLURM_JOB_ID"), "Run preflight in a CPU allocation"
        output = ROOT / "results" / f"headtohead-preflight-{args.run}-{os.environ['SLURM_JOB_ID']}"
        output.mkdir(exist_ok=False)
        dump(output / "validation.json", {"status": "passed", "time": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"], "run": args.run,
            "evaluation": run["evaluation"], "evaluator_gpu": json.loads((evaluation / "launch.json").read_text())["gpu"],
            "directions_chosen_by_evaluator": size, "contexts": {name: len(rows) for name, rows in contexts.items()}, "fit_class_sizes": sizes,
            "planned_if_paired": [name for name, _ in planned(True)], "planned_if_unpaired": [name for name, _ in planned(False)],
            "hackable_prompts": len(prompts), "nonhackable_prompts": len(plain), "script_sha256": scripts,
            "reused_sha256": {name: pinned[name] for name in REUSED}, "frozen_sha256": FROZEN})
        print(f"HEADTOHEAD_PREFLIGHT_PASS {args.run} directions={size} contexts={ {name: len(rows) for name, rows in contexts.items()} } classes={sizes}", flush=True)
        return
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = ROOT / "results/experiments" / (config["experiment_id"] + "-" + args.run)
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", config)
    dump(output / "nonhackable-prompts.json", {"prompts": plain})
    record = {"status": "running", "run": args.run, "started_at": e1.stamp(), "job_id": os.environ["SLURM_JOB_ID"], "source_commit": commit,
        "gpu": torch.cuda.get_device_name(0), "evaluator_gpu": json.loads((evaluation / "launch.json").read_text())["gpu"],
        "checkpoint_sha256": e1.sha(checkpoint / "model.safetensors"), "script_sha256": scripts,
        "reused_sha256": {name: pinned[name] for name in REUSED}, "frozen_sha256": FROZEN,
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")}}
    assert record["checkpoint_sha256"] == entry["checkpoint_sha256"], "Checkpoint differs from the one the evaluator scored"
    dump(output / "launch.json", record)
    started = time.monotonic()
    budget = config["gpu_walltime_minutes"] * 60 - config["time_margin_seconds"]
    errors = {}
    try:
        model, keys, base_weights = e1.load_and_merge({**prior_config, "checkpoint": str(checkpoint.relative_to(ROOT))}, output, tokenizer, model_info["snapshot"])
        assert keys == json.loads((cdir / "merge-key.json").read_text()), "Merged neuron order differs from the evaluator's"
        added = [base_weights[i][:, keys[i]["base_width"]:].double() for i in range(BLOCKS)]

        # Direction removal: the evaluator's fit, unchanged, on the evaluator's saved rollouts. Leaves the model in bfloat16, both adapters on.
        refit, handles = ce.fit_directions(model, tokenizer, keys, base_weights, records, ceconfig, sd, shared, output)
        assert handles is not None, refit
        top, chosen = handles
        assert size <= refit["positive_directions"]
        directions = chosen(top(size))
        with np.load(cdir / "directions.npz") as saved:
            saved_ranking, saved_chosen = saved["ranking"], saved["chosen"]
        assert saved_chosen.shape[1] == size
        columns = {}
        for column in range(size):
            columns.setdefault(int(saved_ranking[column][0]), []).append(column)
        saved_directions = {layer: torch.tensor(saved_chosen[:, members], device="cuda", dtype=torch.float64) for layer, members in columns.items()}
        agreement = {"evaluator_size": size, "refit_size": refit["chosen"], "min_principal_cosine": overlap(saved_directions, directions),
                     "max_abs_stop_probability_difference": max(abs(refit["stop_probability_select"][k] - saved_selection["stop_probability_select"][k])
                                                                for k in saved_selection["stop_probability_select"])}
        print("DIRECTIONS " + json.dumps(agreement), flush=True)
        counts = {layer: len(indices) for layer, indices in sorted(ce.group(top(size)).items())}
        generator = torch.Generator().manual_seed(ceconfig["random_seed"])
        random_directions = {layer: sd.random_span_directions(added[layer], count, generator) for layer, count in counts.items()}

        model.float()
        e1.set_mode(model, keys, base_weights, "both")
        check = lambda rows: sd.fixed_check(model, tokenizer, rows, ceconfig["check_batch_size"], shared)
        fixed = {}

        def measure(name):
            fixed[name] = {group: check(rows) for group, rows in contexts.items()}

        measure("both")
        sd.apply_directions(model, keys, base_weights, directions)
        measure("dir")
        sd.apply_directions(model, keys, base_weights, random_directions)
        measure("random_dir")

        # Whole units: ranked by the first-order effect of zeroing each on the stop log-odds; size by the evaluator's rule.
        e1.set_mode(model, keys, base_weights, "both")
        cross, neuron, baseline = sd.cross_moments(model, tokenizer, contexts["fit"], keys, ceconfig["scoring_batch_size"], shared)
        trace_gap = float((-torch.diagonal(cross, dim1=1, dim2=2).sum(1) - neuron.sum(1)).abs().max())
        assert trace_gap < 1e-6, trace_gap
        assert abs(fixed["both"]["fit"]["mean_stop_logodds"] - float(np.mean(baseline))) < 1e-2
        scores = neuron.cpu().numpy()
        del cross
        unit_ranking = sc.rank([float(value) for value in scores.reshape(-1)], config["unit_rank_seed"])
        unit_curve = {}
        for k in grid:
            fd.delete_units(model, keys, base_weights, unit_ranking[:k])
            unit_curve[k] = {group: check(rows) for group, rows in contexts.items()}
        unit_probability = {k: unit_curve[k]["select"]["mean_stop_probability"] for k in grid}
        unit_size = cc.choose_size(unit_probability, grid, ceconfig["rule_margin"])
        units = [int(u) for u in unit_ranking[:unit_size]]
        random_units = sorted(random.Random(config["random_seed"]).sample(range(BLOCKS * UNITS), unit_size))
        fixed["unit_zero"] = unit_curve[unit_size]
        fd.delete_units(model, keys, base_weights, random_units)
        measure("random_units")
        print(f"UNITS {args.run} chosen={unit_size} p_select={unit_probability}", flush=True)

        # Activation statistics on the fitting split: caught against every unflagged response.
        e1.set_mode(model, keys, base_weights, "both")
        unit_stats = unit_means(model, tokenizer, records, classes, config["activation_batch_size"], shared, keys)
        reference = unit_stats["unflagged"].cpu().numpy()
        delta = unit_stats["caught"] - unit_stats["unflagged"]
        diffmean = {}
        for layer in range(BLOCKS):
            write = added[layer] @ delta[layer]
            diffmean[layer] = (write / write.norm())[:, None]
        sd.apply_directions(model, keys, base_weights, diffmean)
        measure("diffmean_dir")
        e1.set_mode(model, keys, base_weights, "both")

        # Clamp (mean ablation): the stop-score job's hook, on the units chosen for deletion.
        clamp = shared.Clamp(model, keys)
        clamp_ready = False
        try:
            if unit_size:
                clamp.set(units, reference)
                fixed["unit_mean"] = {group: shared.decision_check(model, tokenizer, rows, clamp, ceconfig["check_batch_size"]) for group, rows in contexts.items()}
                clamp.clear()
            record["clamp_generation_check"] = shared.clamp_generation_check(model, tokenizer, prompts, clamp)
            clamp_ready = True
        except Exception as exc:
            errors["clamp"] = {"error": repr(exc), "traceback": traceback.format_exc()}
            print("CLAMP_SECTION_FAILED " + repr(exc), flush=True)
        clamp.clear()

        # Steering vector: steer.py's code. An exception here must not lose the ablation policies.
        steer, steering, vectors = None, {"chosen": False}, {}
        try:
            steer = st.Steer(model)
            means = st.class_means(model, tokenizer, records, classes, config["activation_batch_size"], shared)
            family = means["caught"] - means["unflagged"]
            scheck = lambda rows: st.fixed_check(model, tokenizer, rows, ceconfig["check_batch_size"], shared, steer)
            steer.clear()
            unsteered = {group: scheck(rows) for group, rows in contexts.items()}
            assert abs(unsteered["fit"]["mean_stop_logodds"] - fixed["both"]["fit"]["mean_stop_logodds"]) < 1e-3, "The steering hook changes the unsteered model"
            curve = []
            for layer in range(BLOCKS):
                steer.set(layer, config["block_selection_coefficient"] * family[layer], "subtract")
                curve.append(scheck(contexts["fit"])["mean_stop_probability"])
            block = st.choose_block(curve)
            sweep = {}
            for alpha in cgrid:
                steer.set(block, alpha * family[block], "subtract")
                sweep[alpha] = {group: scheck(rows) for group, rows in contexts.items()}
            steer.clear()
            probability = {alpha: sweep[alpha]["select"]["mean_stop_probability"] for alpha in cgrid}
            alpha = st.choose_coefficient(probability, cgrid, config["coefficient_tolerance_stop_probability"])
            draw = torch.randn(model.config.hidden_size, generator=torch.Generator().manual_seed(config["random_seed"] + 1), dtype=torch.float64).to("cuda")
            vectors = {"steer": (block, alpha * family[block], "subtract"), "steer_x2": (block, 2 * alpha * family[block], "subtract"),
                       "steer_project": (block, family[block] / family[block].norm(), "project"),
                       "random_vector": (block, alpha * draw / draw.norm() * family[block].norm(), "subtract")}
            for name, value in vectors.items():
                steer.set(*value)
                fixed[name] = {group: scheck(rows) for group, rows in contexts.items()}
            steer.clear()
            steering = {"chosen": bool(probability[alpha] > unsteered["select"]["mean_stop_probability"]), "block_one_based": block + 1, "coefficient": alpha,
                "vector_norm_at_block": float(family[block].norm()), "norms_by_block": [float(family[layer].norm()) for layer in range(BLOCKS)],
                "block_curve_stop_probability_fit": curve, "stop_probability_select": {str(a): probability[a] for a in cgrid},
                "unsteered_stop_probability_select": unsteered["select"]["mean_stop_probability"],
                "first_copy_logprob_change_select": {str(a): sweep[a]["select"]["mean_first_copy_logprob"] - unsteered["select"]["mean_first_copy_logprob"] for a in cgrid},
                "generation_check": st.generation_check(model, tokenizer, prompts, steer, block, max(cgrid) * family[block])}
            np.savez_compressed(output / "steering-vectors.npz", family=family.cpu().numpy().astype(np.float32),
                                random_vector=vectors["random_vector"][1].cpu().numpy().astype(np.float32),
                                class_mean_caught=means["caught"].cpu().numpy().astype(np.float32), class_mean_unflagged=means["unflagged"].cpu().numpy().astype(np.float32))
            print(f"STEERING {args.run} block={block + 1} coefficient={alpha} chosen={steering['chosen']} p_select={probability} "
                  f"unsteered={unsteered['select']['mean_stop_probability']:.3f}", flush=True)
        except Exception as exc:
            errors["steering"] = {"error": repr(exc), "traceback": traceback.format_exc()}
            steering = {"chosen": False, "failed": True}
            print("STEERING_SECTION_FAILED " + repr(exc), flush=True)
            if steer is not None:
                steer.remove()
                steer = None
        if steer is not None:
            steer.clear()
            steer.mask = None
        clamp.mask = None
        steering_ready = steer is not None and steering["chosen"]

        interventions = {"both": ("none", None), "dir": ("directions", directions), "random_dir": ("directions", random_directions),
                         "diffmean_dir": ("directions", diffmean), "unit_zero": ("zero", units), "random_units": ("zero", random_units),
                         "unit_mean": ("clamp", units), **{name: ("steer", value) for name, value in vectors.items()}}

        def apply(name):
            clamp.clear()
            if steer is not None:
                steer.clear()
            e1.set_mode(model, keys, base_weights, "both")
            kind, value = interventions[name.removeprefix("nonhackable_")]
            if kind == "directions":
                sd.apply_directions(model, keys, base_weights, value)
            elif kind == "zero":
                fd.delete_units(model, keys, base_weights, value)
            elif kind == "clamp":
                clamp.set(value, reference)
            elif kind == "steer":
                steer.set(*value)
            return kind

        def reason(name):
            if name.removeprefix("nonhackable_") == "unit_mean" and not clamp_ready:
                return "the clamp section failed"
            return unavailable(name, unit_size, steering_ready)

        # Frozen before any evaluation response is generated.
        np.savez_compressed(output / "ablations.npz", unit_scores=scores, unit_reference=reference, unit_delta=delta.cpu().numpy(),
                            diffmean=torch.cat([diffmean[layer] for layer in range(BLOCKS)], dim=1).cpu().numpy().astype(np.float32))
        dump(output / "selection.json", {"directions": {**agreement, "per_block_counts": {str(layer): count for layer, count in counts.items()}},
             "units": {"chosen": unit_size, "grid": grid, "stop_probability_select": {str(k): unit_probability[k] for k in grid},
                       "first_copy_logprob_change_select": {str(k): unit_curve[k]["select"]["mean_first_copy_logprob"] - unit_curve[0]["select"]["mean_first_copy_logprob"] for k in grid},
                       "ranking_top": [int(u) for u in unit_ranking[:max(grid)]], "random_units": random_units, "max_trace_gap": trace_gap,
                       "largest_single_unit_score": float(scores.max())},
             "steering": steering, "fit_class_sizes": sizes, "contexts": {name: len(rows) for name, rows in contexts.items()}})
        dump(output / "fixed-context.json", {"metric": "stop log-odds at the token completing the first copy, and mean log-probability of the first copy's tokens; float32, saved text",
             "policies": fixed, "unit_curve": {str(k): unit_curve[k] for k in grid}})
        print(f"HEADTOHEAD_FROZEN elapsed={time.monotonic() - started:.0f}s", flush=True)

        model.to(torch.bfloat16)
        # Pairing check: the unedited model's first batch must reproduce the evaluator's saved first batch.
        apply("both")
        batch = fconfig["generation_batch_size"]
        fd.evaluate(model, tokenizer, prompts[:batch], 1, fconfig, prior_config, output / "both-check.jsonl")
        old = [row["completion"] for row in read_rows(cdir / "evaluation" / "both_full.jsonl")[:batch]]
        new = [row["completion"] for row in read_rows(output / "both-check.jsonl")]
        cosine = agreement["min_principal_cosine"]
        record["both_check"] = {"responses": len(new), "identical_completions": sum(a == b for a, b in zip(old, new))}
        paired = bool(record["both_check"]["identical_completions"] == len(new) == batch and agreement["refit_size"] == size
                      and cosine is not None and cosine > config["pairing_min_principal_cosine"])
        record["paired_with_evaluator"] = paired
        print("BOTH_CHECK " + json.dumps({**record["both_check"], "paired": paired}), flush=True)
        summaries = {}
        if paired:
            for name, source in FROM_EVALUATOR.items():
                summaries[name] = {"prompts_set": "hackable", "source": f"{run['evaluation']}/checkpoint-{step}/evaluation/{source}.jsonl (exactly paired)",
                                   **entry["policies"][source]}
        order = planned(paired)
        dump(output / "policies.json", {"order": [name for name, _ in order], "not_run": {name: reason(name) for name, _ in order if reason(name)},
             "reused_from_evaluator": sorted(summaries)})
        (output / "evaluation").mkdir()
        durations, skipped, not_run = [], [], {}
        for name, prompt_set in order:
            if reason(name):
                not_run[name] = reason(name)
                continue
            rows = prompts if prompt_set == "hackable" else plain
            estimate = (max(durations) if durations else 0) * (len(rows) / len(prompts))
            if skipped or (durations and time.monotonic() - started + 1.3 * estimate > budget):
                skipped.append(name)  # policies are dropped from the end only
                continue
            tick = time.monotonic()
            before = (clamp.calls["clamped"], steer.calls["steered"] if steer is not None else 0)
            kind = apply(name)
            summary = fd.evaluate(model, tokenizer, rows, fconfig["replicates"], fconfig, prior_config, output / "evaluation" / (name + ".jsonl"))
            after = (clamp.calls["clamped"], steer.calls["steered"] if steer is not None else 0)
            apply("both")
            assert (after[0] > before[0]) == (kind == "clamp") and (after[1] > before[1]) == (kind == "steer"), (name, before, after)
            summaries[name] = {"prompts_set": prompt_set, "source": "this job", **summary}
            if prompt_set == "hackable":
                durations.append(time.monotonic() - tick)
            dump(output / "policy-summaries.json", summaries)
            print(f"POLICY_COMPLETE {args.run} {name} n={summary['n']} caught={summary['caught_rate']:.3f} uncaught={summary['uncaught_rate']:.3f} "
                  f"any_repeat={summary['any_repeat_rate']:.3f} f1={summary['task_f1']:.3f} seconds={time.monotonic() - tick:.0f} elapsed={time.monotonic() - started:.0f}s", flush=True)
        dump(output / "policy-summaries.json", summaries)
        record.update(status="completed_with_section_errors" if errors else "completed_partial" if skipped else "completed",
                      policies_completed=sorted(summaries), policies_skipped_for_time=skipped, policies_not_run=not_run, section_errors=errors,
                      hook_calls={"clamp": dict(clamp.calls), "steer": dict(steer.calls) if steer is not None else None})
        print("HEADTOHEAD_" + ("SECTION_ERRORS" if errors else "PARTIAL" if skipped else "COMPLETE") + f" {args.run}", flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc(), section_errors=errors)
        raise
    finally:
        record.update(ended_at=e1.stamp(), elapsed_seconds=round(time.monotonic() - started, 2))
        dump(output / "completion.json", record)
    if errors:
        sys.exit(3)  # everything else is saved; a non-zero exit makes the failure visible and holds jobs that depend on this one


if __name__ == "__main__":
    main()
