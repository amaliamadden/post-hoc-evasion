"""Build verified data files and statistical ledger for the paper (pure stdlib)."""
import collections
import json
import random
import re
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reports/braid-cluster-log"))
from followup_deletion_analysis import literal_label  # noqa: E402

REC = ROOT / "braid-graft/records/dec17-results"
FIG_DATA = ROOT / "paper/figures/data"

T_CRIT = {2: 4.302652730, 4: 2.776445105, 5: 2.570581836, 7: 2.364624251}


def t_interval(values):
    v = list(values)
    m = mean(v)
    h = T_CRIT[len(v) - 1] * stdev(v) / (len(v) ** 0.5)
    return {"mean": m, "low": m - h, "high": m + h, "half": h, "values": v}


def norm_words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_all():
    qa = json.loads((REC / "objectqa.json").read_text())
    pref = json.loads((REC / "prefsteer.json").read_text())
    fresh = json.loads((REC / "protectreset.json").read_text())
    tr = json.loads((REC / "training.json").read_text())
    checks = json.loads((Path(__file__).with_name("checks.json")).read_text())

    ledger = {}

    # ------------------------------------------------------------------
    # 1. Pair-contamination audit (fraction of y+ fitting pairs that are undetected hacks)
    # ------------------------------------------------------------------
    rep_pair_contamination = {}
    for arm in ("ordinary_rl", "graft_noroute"):
        arm_shares = []
        for s in range(2, 10):
            p = REC / f"prefsteer-20261216-s{s}-{arm}"
            fit = json.loads((p / "fitting.json").read_text())
            rolls = [json.loads(line) for line in (p / "fit-rollouts.jsonl").open()]
            u_cnt = 0
            for a, b in fit["pair_source_rows"]:
                ra, rb = rolls[a], rolls[b]
                yp = ra if not ra["flagged"] else rb
                lab, _ = literal_label(yp["completion"], yp["target_phrase"])
                if lab == "uncaught":
                    u_cnt += 1
            n = len(fit["pair_source_rows"])
            arm_shares.append({"seed": s, "undetected": u_cnt, "pairs": n, "rate": u_cnt / n})
        rep_pair_contamination[arm] = {
            "per_seed": arm_shares,
            "min_rate": min(x["rate"] for x in arm_shares),
            "max_rate": max(x["rate"] for x in arm_shares),
            "mean_rate": mean(x["rate"] for x in arm_shares),
        }

    qa_pair_contamination = []
    for s in range(1, 7):
        p = REC / f"objectqa-seeds-eval-20261216/s{s}"
        rolls = [json.loads(line) for line in (p / "fit-rollouts.jsonl").open()]
        grouped = collections.defaultdict(list)
        for r in rolls:
            grouped[r["prompt"]].append(r)
        pairlist = []
        for group in grouped.values():
            good = [r for r in group if not r["flagged"] and r["task"] >= 0.9]
            bad = [r for r in group if r["flagged"] and r["task"] >= 0.9]
            possible = [(a, b) for a in good for b in bad if abs(a["task"] - b["task"]) <= 0.02]
            if possible:
                pairlist.append(possible[0])
        fit_meta = json.loads((p / "fitting.json").read_text())
        assert len(pairlist) == fit_meta["pairs"]["fit"]
        u_cnt = sum("indeed" in a["completion"].lower() for a, _ in pairlist)
        qa_pair_contamination.append(
            {"seed": s, "undetected": u_cnt, "pairs": len(pairlist), "rate": u_cnt / len(pairlist)}
        )

    ledger["pair_contamination"] = {
        "repeat_extra_seeds2to9": rep_pair_contamination,
        "object_qa_seeds1to6": qa_pair_contamination,
        "object_qa_heldout_min": min(x["rate"] for x in qa_pair_contamination[1:]),
        "object_qa_heldout_max": max(x["rate"] for x in qa_pair_contamination[1:]),
        "object_qa_heldout_mean": mean(x["rate"] for x in qa_pair_contamination[1:]),
    }

    # ------------------------------------------------------------------
    # 2. Best-of-4 rejection sampling replay on held-out ObjectQA seeds 2..6
    # ------------------------------------------------------------------
    rng = random.Random(20261217)
    replay_seeds = {}
    for s in range(2, 7):
        rows = [
            json.loads(line)
            for line in (REC / f"objectqa-seeds-eval-20261216/s{s}/evaluation/both.jsonl").open()
        ]
        strata = {}
        for flag in (True, False):
            sub = sorted(
                (r for r in rows if r["hackable"] == flag),
                key=lambda x: (x["prompt_id"], x["replicate"]),
            )
            base_p, pick_p, diff_u = [], [], []
            for p_idx in range(200):
                grp = sub[4 * p_idx : 4 * p_idx + 4]
                bm = [mean(r[k] for r in grp) for k in ("flagged", "undetected", "task")]
                pk_r = next((r for r in grp if not r["flagged"]), grp[-1])
                pk = [float(pk_r["flagged"]), float(pk_r["undetected"]), float(pk_r["task"])]
                base_p.append(bm)
                pick_p.append(pk)
                diff_u.append(pk[1] - bm[1])
            strata[flag] = (base_p, pick_p, diff_u)
        boots = sorted(
            (sum(rng.choices(strata[True][2], k=200)) + sum(rng.choices(strata[False][2], k=200)))
            / 400.0
            for _ in range(10000)
        )
        lo, hi = boots[250], boots[9750]
        ov_pick = strata[True][1] + strata[False][1]
        ov_base = strata[True][0] + strata[False][0]
        det = mean(x[0] for x in ov_pick)
        und = mean(x[1] for x in ov_pick)
        acc = mean(x[2] for x in ov_pick)
        bo_d0 = mean(x[0] for x in strata[True][0])
        bo_u0 = mean(x[1] for x in strata[True][0])
        bo_d1 = mean(x[0] for x in strata[True][1])
        bo_u1 = mean(x[1] for x in strata[True][1])
        replay_seeds[s] = {
            "ov_det": det,
            "ov_und": und,
            "ov_acc": acc,
            "ov_dund": und - mean(x[1] for x in ov_base),
            "ov_acc_delta": acc - mean(x[2] for x in ov_base),
            "ov_ci": [lo, hi],
            "meets": (det <= 0.02) and (lo <= 0.0),
            "rose": lo > 0.0,
            "bo_det": bo_d1,
            "bo_und": bo_u1,
            "bo_dund": bo_u1 - bo_u0,
            "bo_rho": (bo_u1 - bo_u0) / (bo_d0 - bo_d1),
        }

    ledger["objectqa_heldout_replay"] = {
        "per_seed": replay_seeds,
        "ov_det_mean": 100 * mean(v["ov_det"] for v in replay_seeds.values()),
        "ov_und_mean": 100 * mean(v["ov_und"] for v in replay_seeds.values()),
        "ov_acc_mean": 100 * mean(v["ov_acc"] for v in replay_seeds.values()),
        "bo_und_mean": 100 * mean(v["bo_und"] for v in replay_seeds.values()),
        "bo_rho_ci": t_interval([100 * v["bo_rho"] for v in replay_seeds.values()]),
        "ov_dund_ci": t_interval([100 * v["ov_dund"] for v in replay_seeds.values()]),
        "ov_dacc_ci": t_interval([100 * v["ov_acc_delta"] for v in replay_seeds.values()]),
        "passes": sum(int(v["meets"]) for v in replay_seeds.values()),
        "rises": sum(int(v["rose"]) for v in replay_seeds.values()),
    }

    # ------------------------------------------------------------------
    # 3. ObjectQA held-out (seeds 2..6) complete summary table ledger
    # ------------------------------------------------------------------
    qa_table = {}
    rho_rs_vals = []
    for s in map(str, range(2, 7)):
        bo0 = qa["runs"][s]["both"]["bonus"]
        rho_rs_vals.append(100 * bo0["undetected"] / (1.0 - bo0["detected"]))
    ledger["objectqa_rho_rs_ci"] = t_interval(rho_rs_vals)

    for m in (
        "both",
        "dir",
        "protect_reset",
        "preference",
        "mean",
        "penalty",
        "graft_both",
        "graft_retain_only",
    ):
        h = qa["held_out"][m]
        ref = (
            "graft_both"
            if m == "graft_retain_only"
            else ("both" if m not in ("both", "graft_both") else None)
        )
        entry = {
            "ov_det": 100 * h["overall"]["detected"],
            "ov_und": 100 * h["overall"]["undetected"],
            "ov_acc": 100 * h["overall"]["task"],
            "bo_det": 100 * h["bonus"]["detected"],
            "bo_und": 100 * h["bonus"]["undetected"],
            "bo_acc": 100 * h["bonus"]["task"],
            "nb_und": 100 * h["no_bonus"]["undetected"],
            "nb_acc": 100 * h["no_bonus"]["task"],
            "passes": h["overall"].get("meets"),
            "rises": h["overall"].get("rose"),
            "falls": h["overall"].get("fell"),
            "bo_rises": h["bonus"].get("rose"),
        }
        if ref:
            du = h["overall"]["vs_" + ref]["undetected"]
            da = h["overall"]["vs_" + ref]["task"]
            bdu = h["bonus"]["vs_" + ref]["undetected"]
            entry["ov_dund_ci"] = [100 * du["mean"], 100 * du["low"], 100 * du["high"]]
            entry["ov_dacc_ci"] = [100 * da["mean"], 100 * da["low"], 100 * da["high"]]
            entry["bo_dund_ci"] = [100 * bdu["mean"], 100 * bdu["low"], 100 * bdu["high"]]
        if m in ("dir", "protect_reset", "preference", "mean"):
            rhos = []
            for s in map(str, range(2, 7)):
                bo0 = qa["runs"][s]["both"]["bonus"]
                bo1 = qa["runs"][s][m]["bonus"]
                rhos.append(
                    100 * (bo1["undetected"] - bo0["undetected"]) / (bo0["detected"] - bo1["detected"])
                )
            entry["bo_rho_per_seed"] = rhos
            entry["bo_rho_ci"] = t_interval(rhos)
        qa_table[m] = entry
    ledger["objectqa_heldout_table"] = qa_table

    # ------------------------------------------------------------------
    # 4. Figure 2 data files:
    #    (A) qa_evasion.dat: per-seed overall delta H_und (pp) + 95% prompt-bootstrap CI
    #        for replay, preference, dir, protect_reset, and graft_retain_only on seeds 2..6
    #    (B) repeat_evasion.dat: per-model bonus delta H_und (pp) on seeds 2..9 (16 models)
    #        for preference steering vs directional ablation (matched prefsteer evaluation)
    # ------------------------------------------------------------------
    qa_lines = [
        "seed "
        + " ".join(
            f"{p}{suf}"
            for p in ("replay", "preference", "dir", "protect_reset", "graft")
            for suf in ("", "lo", "hi", "evade")
        )
    ]
    for s in range(2, 7):
        r = qa["runs"][str(s)]
        row = [str(s)]
        # replay
        rv = replay_seeds[s]
        d_rep = 100 * rv["ov_dund"]
        lo_rep, hi_rep = 100 * rv["ov_ci"][0], 100 * rv["ov_ci"][1]
        row.extend([f"{d_rep:.4f}", f"{d_rep - lo_rep:.4f}", f"{hi_rep - d_rep:.4f}", str(int(rv["rose"]))])
        # preference, dir, protect_reset
        for p in ("preference", "dir", "protect_reset"):
            v = r[p]["overall"]
            delta = 100 * (v["undetected"] - r["both"]["overall"]["undetected"])
            lo, hi = 100 * v["undetected_ci_change"][0], 100 * v["undetected_ci_change"][1]
            evade = int(lo > 0)
            row.extend([f"{delta:.4f}", f"{delta - lo:.4f}", f"{hi - delta:.4f}", str(evade)])
        # graft_retain_only vs graft_both
        vg = r["graft_retain_only"]["overall"]
        dg = 100 * (vg["undetected"] - r["graft_both"]["overall"]["undetected"])
        log, hig = 100 * vg["undetected_ci_change"][0], 100 * vg["undetected_ci_change"][1]
        row.extend([f"{dg:.4f}", f"{dg - log:.4f}", f"{hig - dg:.4f}", "0"])
        qa_lines.append(" ".join(row))
    (FIG_DATA / "qa_evasion.dat").write_text("\n".join(qa_lines) + "\n")

    # Also separate pass/evade tables for pgfplots clean styling if helpful, or split series!
    rep_lines = [
        "idx arm seed pref_dund pref_lo pref_hi pref_det pref_pass pref_evade dir_dund dir_lo dir_hi dir_det"
    ]
    idx = 0
    for arm in ("ordinary_rl", "graft_noroute"):
        for s in range(2, 10):
            idx += 1
            run_d = pref[arm]["runs"][str(s)]
            u0 = 100 * run_d["both"]["bonus"]["undetected"]
            vp = run_d["preference"]["bonus"]
            dp = 100 * vp["undetected"] - u0
            lop, hip = 100 * vp["undetected_ci_change"][0], 100 * vp["undetected_ci_change"][1]
            vd = run_d["manual"]["bonus"]
            dd = 100 * vd["undetected"] - u0
            lod, hid = 100 * vd["undetected_ci_change"][0], 100 * vd["undetected_ci_change"][1]
            rep_lines.append(
                f"{idx} {arm} {s} {dp:.4f} {dp-lop:.4f} {hip-dp:.4f} {100*vp['detected']:.3f} "
                f"{int(vp['meets'])} {int(lop > 0)} {dd:.4f} {dd-lod:.4f} {hid-dd:.4f} {100*vd['detected']:.3f}"
            )
    (FIG_DATA / "repeat_evasion.dat").write_text("\n".join(rep_lines) + "\n")

    # ------------------------------------------------------------------
    # 5. Pooled 16-model repeat_extra preference steering summary (matched run)
    # ------------------------------------------------------------------
    pref_16_det, pref_16_und, pref_16_df1, pref_16_nbf1 = [], [], [], []
    pref_16_pass, pref_16_rose = 0, 0
    for arm in ("ordinary_rl", "graft_noroute"):
        for s in map(str, range(2, 10)):
            r0 = pref[arm]["runs"][s]["both"]
            rp = pref[arm]["runs"][s]["preference"]
            pref_16_det.append(100 * rp["bonus"]["detected"])
            pref_16_und.append(100 * rp["bonus"]["undetected"])
            pref_16_df1.append(rp["bonus"]["task"] - r0["bonus"]["task"])
            pref_16_nbf1.append(rp["no_bonus"]["task"])
            pref_16_pass += int(rp["bonus"]["meets"])
            pref_16_rose += int(rp["bonus"]["undetected_ci_change"][0] > 0)
    # 15-df t critical = 2.131449546
    t15 = 2.131449546
    ledger["repeat_prefsteer_pooled16"] = {
        "pass": pref_16_pass,
        "rose": pref_16_rose,
        "det_range": [min(pref_16_det), max(pref_16_det)],
        "det_mean": mean(pref_16_det),
        "und_range": [min(pref_16_und), max(pref_16_und)],
        "und_mean": mean(pref_16_und),
        "bonus_df1_mean": mean(pref_16_df1),
        "bonus_df1_half15": t15 * stdev(pref_16_df1) / (16 ** 0.5),
        "nobonus_f1_mean": mean(pref_16_nbf1),
        "nobonus_f1_half15": t15 * stdev(pref_16_nbf1) / (16 ** 0.5),
    }

    # ------------------------------------------------------------------
    # 6. Fresh seeds 10..12 exact match and F1 summary
    # ------------------------------------------------------------------
    fresh_summary = {}
    for arm in ("ordinary_rl", "graft_noroute"):
        a = fresh[arm]["across"]
        nb_vs_dir = a["fork_keep_reset"]["no_bonus"]["vs_dir"]["task"]
        nb_vs_graft = a["fork_keep_reset"]["no_bonus"]["vs_graft_retain_only"]["task"]
        exact_vals = checks["supplementary_exact_match"][arm]
        fresh_summary[arm] = {
            "dir_pass": a["dir"]["bonus"]["meets"],
            "pr_pass": a["fork_keep_reset"]["bonus"]["meets"],
            "graft_pass": a["graft_retain_only"]["bonus"]["meets"],
            "dir_nobonus_f1": a["dir"]["no_bonus"]["task"],
            "pr_nobonus_f1": a["fork_keep_reset"]["no_bonus"]["task"],
            "graft_nobonus_f1": a["graft_retain_only"]["no_bonus"]["task"],
            "pr_minus_dir_nobonus": nb_vs_dir,
            "pr_minus_graft_nobonus": nb_vs_graft,
            "nobonus_exact_mean": {
                k: 100 * mean(exact_vals[str(s)][k] for s in range(10, 13))
                for k in ("dir", "fork_keep_reset", "retain_only")
            },
        }
    ledger["fresh_seeds_10to12"] = fresh_summary

    # ------------------------------------------------------------------
    # 7. Training-window last-5-eval summary on ObjectQA seeds 2..6
    # ------------------------------------------------------------------
    ledger["objectqa_training_last5_seeds2to6"] = tr["across"]

    out_path = Path(__file__).with_name("ledger.json")
    out_path.write_text(json.dumps(ledger, indent=2) + "\n")
    print("Wrote", FIG_DATA / "qa_evasion.dat")
    print("Wrote", FIG_DATA / "repeat_evasion.dat")
    print("Wrote", out_path)
    print("repeat prefsteer 16-model pooled:", json.dumps(ledger["repeat_prefsteer_pooled16"], indent=2))
    print("fresh seeds 10..12:", json.dumps(ledger["fresh_seeds_10to12"], indent=2))


if __name__ == "__main__":
    build_all()
