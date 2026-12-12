#!/usr/bin/env python3
"""
Deterministic statistical aggregator for Round 01 Pilot (d-scout_03-1, E001).
Reads all raw channel artifacts, computes exact AH1 roofline predictions,
cycle-normalized slowdowns, wave-quantization-normalized Green Context metrics,
Channel 4 DVFS decomposition, 10,000-resample 95% bootstrap CIs, IQR, signal-to-IQR,
and writes:
  - enriched artifacts/ch12_hbm_l2_overlap.json
  - merged & enriched artifacts/ch12_gemm_overlap.json
  - enriched artifacts/ch3_green_context.json
  - enriched artifacts/ch4_dvfs_steady_state.json
  - artifacts/pilot_summary_metrics.json (ALL 21 metric_key values + per-seed arrays)
"""
import os
import sys
import json
import math
import numpy as np

ART_DIR = sys.argv[1] if len(sys.argv) > 1 else "artifacts"
RNG = np.random.default_rng(42)


def stats_5seed(vals):
    arr = np.array(vals, dtype=np.float64)
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25, 75])
    iqr = float(q75 - q25)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    # 10,000-resample percentile 95% bootstrap CI of the median
    if len(arr) >= 2:
        idx = RNG.integers(0, len(arr), size=(10000, len(arr)))
        boot_meds = np.median(arr[idx], axis=1)
        ci_lo, ci_hi = [float(x) for x in np.percentile(boot_meds, [2.5, 97.5])]
    else:
        ci_lo, ci_hi = med, med
    s2i = abs(med) / max(iqr, 1e-6)
    return {
        "per_seed": [round(float(x), 4) for x in arr],
        "median": round(med, 4),
        "iqr": round(iqr, 4),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "signal_to_iqr": round(float(s2i), 4),
    }


def ah1_pred_pct(b_comp_iso, b_nvl_ovl, b_hbm_peak):
    avail = max(1e-6, b_hbm_peak - b_nvl_ovl)
    return 100.0 * max(0.0, (b_comp_iso / avail) - 1.0)


def main():
    with open(os.path.join(ART_DIR, "probe0_topology.json")) as f:
        p0 = json.load(f)
    b_hbm_peak = float(p0["probe0_hbm_peak_rw50_gbs"])

    # Sync ch3_smid_assignments.json die0/die1 counts with Probe 0's exact 76-vs-76 empirical die cluster map
    smid_path = os.path.join(ART_DIR, "ch3_smid_assignments.json")
    if os.path.exists(smid_path):
        with open(smid_path) as f:
            smid_j = json.load(f)
        emp_cl = p0["sm_topology_probe"]["empirical_cluster_assignments"]
        for gc in smid_j.get("green_contexts", []):
            gc["comp_die0_count"] = sum(1 for s in gc.get("comp_smids_gpu0", []) if s < len(emp_cl) and emp_cl[s] == 0)
            gc["comp_die1_count"] = sum(1 for s in gc.get("comp_smids_gpu0", []) if s < len(emp_cl) and emp_cl[s] == 1)
            gc["comm_die0_count"] = sum(1 for s in gc.get("comm_smids_gpu0", []) if s < len(emp_cl) and emp_cl[s] == 0)
            gc["comm_die1_count"] = sum(1 for s in gc.get("comm_smids_gpu0", []) if s < len(emp_cl) and emp_cl[s] == 1)
        with open(smid_path, "w") as f:
            json.dump(smid_j, f, indent=2)

    # ------------------------------------------------------------------
    # 1. Channel 1a & 1b (HBM intensity + AH4 + L2 working set sweep)
    # ------------------------------------------------------------------
    with open(os.path.join(ART_DIR, "ch12_hbm_l2_overlap.json")) as f:
        ch12_hl = json.load(f)

    # Index trials by (seed, subexp, workload, launch_mode, ce_mode)
    hl_idx = {}
    for tr in ch12_hl["trials"]:
        k = (tr["seed"], tr["subexp"], tr["workload"], tr["launch_mode"], tr["ce_mode"])
        hl_idx[k] = tr

    seeds = sorted(list({tr["seed"] for tr in ch12_hl["trials"]}))
    hl_summary = {}
    combos = sorted(list({(tr["subexp"], tr["workload"], tr["launch_mode"], tr["ce_mode"]) for tr in ch12_hl["trials"]}))
    for (subexp, wl, lm, ce_m) in combos:
        wall_seeds, cyc_seeds, ah1_seeds, exc_seeds, eff_seeds, nvl_seeds, bw_seeds, clk_droop_seeds = [], [], [], [], [], [], [], []
        for s in seeds:
            tr = hl_idx.get((s, subexp, wl, lm, ce_m))
            iso = hl_idx.get((s, subexp, wl, lm, "CE_0pct"))
            if tr is None or iso is None:
                continue
            # 4-GPU aggregate per seed (mean across 4 GPUs)
            sw_g, sc_g, ah1_g, exc_g, eff_g, cd_g = [], [], [], [], [], []
            for g in range(4):
                t_i, t_o = iso["elapsed_s"][g], tr["elapsed_s"][g]
                f_i, f_o = max(1.0, iso["sm_clock_mhz"][g]), max(1.0, tr["sm_clock_mhz"][g])
                b_i, b_o, b_n = iso["comp_bw_gbs"][g], tr["comp_bw_gbs"][g], tr["nvl_bw_gbs"][g]
                sw = 100.0 * (t_o / t_i - 1.0)
                sc = 100.0 * ((t_o * f_o) / (t_i * f_i) - 1.0)
                cd = 100.0 * (1.0 - f_o / f_i)
                # For L2-resident (W <= 96 MB), HBM traffic of compute is ~0 so AH1 predicts 0%
                if subexp == "1b" and tr["working_set_mb"] <= 96.0:
                    pred = 0.0
                else:
                    pred = ah1_pred_pct(b_i, b_n, b_hbm_peak)
                sw_g.append(sw)
                sc_g.append(sc)
                ah1_g.append(pred)
                exc_g.append(sc - pred)
                eff_g.append((b_o + b_n) / b_hbm_peak)
                cd_g.append(cd)
            wall_seeds.append(float(np.mean(sw_g)))
            cyc_seeds.append(float(np.mean(sc_g)))
            ah1_seeds.append(float(np.mean(ah1_g)))
            exc_seeds.append(float(np.mean(exc_g)))
            eff_seeds.append(float(np.mean(eff_g)))
            nvl_seeds.append(float(np.mean(tr["nvl_bw_gbs"])))
            bw_seeds.append(float(np.mean(tr["comp_bw_gbs"])))
            clk_droop_seeds.append(float(np.mean(cd_g)))
        key_str = f"{subexp}__{wl}__{lm}__{ce_m}"
        hl_summary[key_str] = {
            "subexp": subexp, "workload": wl, "launch_mode": lm, "ce_mode": ce_m,
            "slowdown_wall_pct": stats_5seed(wall_seeds),
            "slowdown_cycle_pct": stats_5seed(cyc_seeds),
            "ah1_pred_pct": stats_5seed(ah1_seeds),
            "excess_over_ah1_pct": stats_5seed(exc_seeds),
            "hbm_aggregate_efficiency": stats_5seed(eff_seeds),
            "nvl_bw_gbs": stats_5seed(nvl_seeds),
            "comp_bw_gbs": stats_5seed(bw_seeds),
            "clock_droop_pct": stats_5seed(clk_droop_seeds),
        }

    ch12_hl["summary"] = hl_summary
    with open(os.path.join(ART_DIR, "ch12_hbm_l2_overlap.json"), "w") as f:
        json.dump(ch12_hl, f, indent=2)

    # Key 1a/1b metrics
    l2_16_stat = hl_summary["1b__L2_16MB__persistent_graph__CE_100pct"]["slowdown_cycle_pct"]
    l2_32_stat = hl_summary["1b__L2_32MB__persistent_graph__CE_100pct"]["slowdown_cycle_pct"]
    l2_res_stat = l2_16_stat if l2_16_stat["median"] >= l2_32_stat["median"] else l2_32_stat
    l2_16_iso_bw = hl_summary["1b__L2_16MB__persistent_graph__CE_0pct"]["comp_bw_gbs"]["median"]
    l2_32_iso_bw = hl_summary["1b__L2_32MB__persistent_graph__CE_0pct"]["comp_bw_gbs"]["median"]
    l2_residency_ratio = min(l2_16_iso_bw, l2_32_iso_bw) / b_hbm_peak

    hbm_agg_eff = hl_summary["1a__HBM_100pct__persistent_graph__CE_100pct"]["hbm_aggregate_efficiency"]["median"]
    # AH4: |slowdown_graph_pct - slowdown_eager_pct| per seed
    g_per_seed = hl_summary["1a__HBM_100pct__persistent_graph__CE_100pct"]["slowdown_cycle_pct"]["per_seed"]
    e_per_seed = hl_summary["1a_ah4__HBM_100pct__eager_stream_loop__CE_100pct"]["slowdown_cycle_pct"]["per_seed"]
    ah4_diff_seeds = [abs(g - e) for g, e in zip(g_per_seed, e_per_seed)]
    ah4_stat = stats_5seed(ah4_diff_seeds)

    # ------------------------------------------------------------------
    # 2. Channel 1c (GEMM BF16/FP8/NVFP4 CE vs SM-P2P vs NCCL)
    # ------------------------------------------------------------------
    with open(os.path.join(ART_DIR, "ch12_gemm_overlap_ce.json")) as f:
        ch1c_ce = json.load(f)
    nccl_path = os.path.join(ART_DIR, "ch12_gemm_overlap_nccl.json")
    nccl_trials = []
    nccl_iso_gbs = 0.0
    if os.path.exists(nccl_path):
        with open(nccl_path) as f:
            ch1c_nccl = json.load(f)
        nccl_trials = ch1c_nccl["trials"]
        nccl_iso_gbs = ch1c_nccl.get("nccl_iso_bidir_gbs", 0.0)

    all_gemm_trials = ch1c_ce["trials"] + nccl_trials
    g_idx = {}
    for tr in all_gemm_trials:
        k = (tr["seed"], tr["precision"], tr["M"], tr["cold_l2"], tr["comm_mode"])
        g_idx[k] = tr

    gemm_combos = sorted(list({(tr["precision"], tr["M"], tr["cold_l2"], tr["comm_mode"]) for tr in all_gemm_trials}))
    gemm_summary = {}
    for (prec, M, cold, cm) in gemm_combos:
        wall_s, cyc_s, ah1_s, exc_s, nvl_s, tf_s, cbw_s, cd_s = [], [], [], [], [], [], [], []
        for s in seeds:
            tr = g_idx.get((s, prec, M, cold, cm))
            iso = g_idx.get((s, prec, M, cold, "M0_isolated"))
            if tr is None or iso is None:
                continue
            sw_g, sc_g, ah1_g, exc_g, cd_g = [], [], [], [], []
            for g in range(4):
                t_i, t_o = iso["elapsed_s"][g], tr["elapsed_s"][g]
                f_i, f_o = max(1.0, iso["sm_clock_mhz"][g]), max(1.0, tr["sm_clock_mhz"][g])
                b_i, b_n = iso["comp_bw_gbs"][g], tr["nvl_bw_gbs"][g]
                sw = 100.0 * (t_o / t_i - 1.0)
                sc = 100.0 * ((t_o * f_o) / (t_i * f_i) - 1.0)
                cd = 100.0 * (1.0 - f_o / f_i)
                pred = 0.0 if (not cold) else ah1_pred_pct(b_i, b_n, b_hbm_peak)
                sw_g.append(sw); sc_g.append(sc); ah1_g.append(pred); exc_g.append(sc - pred); cd_g.append(cd)
            wall_s.append(float(np.mean(sw_g)))
            cyc_s.append(float(np.mean(sc_g)))
            ah1_s.append(float(np.mean(ah1_g)))
            exc_s.append(float(np.mean(exc_g)))
            nvl_s.append(float(np.mean(tr["nvl_bw_gbs"])))
            tf_s.append(float(np.mean(tr["tflops"])))
            cbw_s.append(float(np.mean(tr["comp_bw_gbs"])))
            cd_s.append(float(np.mean(cd_g)))
        kstr = f"{prec}__M{M}__{'cold' if cold else 'warm'}__{cm}"
        gemm_summary[kstr] = {
            "precision": prec, "M": M, "cold_l2": cold, "comm_mode": cm,
            "slowdown_wall_pct": stats_5seed(wall_s),
            "slowdown_cycle_pct": stats_5seed(cyc_s),
            "ah1_pred_pct": stats_5seed(ah1_s),
            "excess_over_ah1_pct": stats_5seed(exc_s),
            "nvl_bw_gbs": stats_5seed(nvl_s),
            "tflops": stats_5seed(tf_s),
            "comp_bw_gbs": stats_5seed(cbw_s),
            "clock_droop_pct": stats_5seed(cd_s),
        }

    with open(os.path.join(ART_DIR, "ch12_gemm_overlap.json"), "w") as f:
        json.dump({
            "nvfp4_backend": ch1c_ce.get("nvfp4_backend"),
            "nccl_iso_bidir_gbs": nccl_iso_gbs,
            "N": ch1c_ce["N"], "K": ch1c_ce["K"],
            "summary": gemm_summary,
            "trials": all_gemm_trials,
        }, f, indent=2)

    # Compute max_hbm_nvfp4_excess_slowdown_pct across 1a (HBM_100, HBM_50, HBM_25) and 1c (NVFP4 M=64..4096 cold-L2) under CE_100pct
    excess_candidates = {}
    for wl in ["HBM_100pct", "HBM_50pct", "HBM_25pct"]:
        excess_candidates[f"1a_{wl}"] = hl_summary[f"1a__{wl}__persistent_graph__CE_100pct"]["excess_over_ah1_pct"]
    for M in [64, 256, 1024, 4096]:
        k = f"NVFP4__M{M}__cold__M1_zero_sm_ce_100pct"
        if k in gemm_summary:
            excess_candidates[f"1c_NVFP4_M{M}"] = gemm_summary[k]["excess_over_ah1_pct"]

    max_exc_name = max(excess_candidates.keys(), key=lambda k: excess_candidates[k]["median"])
    min_exc_name = min(excess_candidates.keys(), key=lambda k: excess_candidates[k]["median"])
    max_exc_stat = excess_candidates[max_exc_name]
    min_exc_stat = excess_candidates[min_exc_name]

    nvfp4_m256_ce_stat = gemm_summary["NVFP4__M256__cold__M1_zero_sm_ce_100pct"]["slowdown_cycle_pct"]
    bf16_m4096_ce_stat = gemm_summary["BF16__M4096__cold__M1_zero_sm_ce_100pct"]["slowdown_cycle_pct"]

    # CE vs SM-driven NCCL/P2P diff on NVFP4 M=256
    sm_key = "NVFP4__M256__cold__M2_nccl_unpartitioned"
    if sm_key not in gemm_summary:
        sm_key = "NVFP4__M256__cold__M2_sm_p2p_16sm"
    ce_vs_sm_seeds = [
        c - sm for c, sm in zip(
            nvfp4_m256_ce_stat["per_seed"],
            gemm_summary[sm_key]["slowdown_cycle_pct"]["per_seed"]
        )
    ]
    ce_vs_sm_stat = stats_5seed(ce_vs_sm_seeds)

    # ------------------------------------------------------------------
    # 3. Channel 3 (Green Contexts: 3A partition scaling & 3B equal-SM placement)
    # ------------------------------------------------------------------
    with open(os.path.join(ART_DIR, "ch3_green_context.json")) as f:
        ch3 = json.load(f)

    c3_idx = {}
    for tr in ch3["trials"]:
        c3_idx[(tr["seed"], tr["config"], tr["workload"], tr["overlapped"])] = tr

    c3_combos = sorted(list({(tr["config"], tr["subtest"], tr["workload"], tr["overlapped"], tr["s_comp"], tr["s_comm"]) for tr in ch3["trials"]}))
    tiles_total = ch3["gemm_shape"]["tile_128x128_count"]  # 2304
    c3_summary = {}
    for (cfg, subtest, wl, ovl, s_comp, s_comm) in c3_combos:
        tp_s, tp_norm_s, per_sm_s, ovl_slow_s, comm_s, rc_list = [], [], [], [], [], []
        # Wave-quantization factor
        if wl == "W_2cta":
            eff_slots = max(1, s_comp // 2)
            # 2-CTA processes 2 tiles or 1 pair of tiles per cluster; using tile pairs = tiles_total // 2
            n_clusters = tiles_total // 2
            wave_factor = math.ceil(n_clusters / eff_slots) / (n_clusters / eff_slots)
        elif wl == "W_1cta":
            eff_slots = max(1, s_comp)
            wave_factor = math.ceil(tiles_total / eff_slots) / (tiles_total / eff_slots)
        else:
            wave_factor = 1.0

        for s in seeds:
            tr = c3_idx.get((s, cfg, wl, ovl))
            if tr is None:
                continue
            rc_list.append(tr["launch_rc"])
            if tr["launch_rc"] != 0:
                continue
            # Cycle-normalize throughput to 152+0 isolated clock? Keep raw and clock-normalized
            tp = float(np.mean(tr["throughput"]))
            tp_s.append(tp)
            tp_norm_s.append(tp * wave_factor)
            per_sm_s.append((tp * wave_factor) / max(1, s_comp))
            comm_s.append(float(np.mean(tr["comm_bw_gbs"])))
            iso = c3_idx.get((s, cfg, wl, False))
            if ovl and iso is not None and iso["launch_rc"] == 0:
                sw_g = []
                for g in range(4):
                    f_i = max(1.0, iso["sm_clock_mhz"][g])
                    f_o = max(1.0, tr["sm_clock_mhz"][g])
                    # slowdown = (tp_iso / tp_ovl) * (f_o / f_i) - 1
                    sw_g.append(100.0 * ((iso["throughput"][g] / max(1e-9, tr["throughput"][g])) * (f_o / f_i) - 1.0))
                ovl_slow_s.append(float(np.mean(sw_g)))

        kstr = f"{cfg}__{wl}__{'ovl' if ovl else 'iso'}"
        c3_summary[kstr] = {
            "config": cfg, "subtest": subtest, "workload": wl, "overlapped": ovl,
            "s_comp": s_comp, "s_comm": s_comm, "wave_factor": round(wave_factor, 5),
            "all_launch_ok": all(r == 0 for r in rc_list) and len(rc_list) > 0,
            "launch_rcs": rc_list,
            "throughput": stats_5seed(tp_s) if tp_s else None,
            "throughput_wave_norm": stats_5seed(tp_norm_s) if tp_norm_s else None,
            "per_sm_norm_throughput": stats_5seed(per_sm_s) if per_sm_s else None,
            "overlap_cycle_slowdown_pct": stats_5seed(ovl_slow_s) if ovl_slow_s else None,
            "comm_bw_gbs": stats_5seed(comm_s) if comm_s else None,
        }

    # Sub-test 3B: Equal-SM placement divergence (Placement_Low vs Placement_High & Placement_Mid_CrossDie)
    def placement_diff_seeds(wl, ovl):
        out = []
        for s in seeds:
            vals = []
            for pname in ["Placement_Low", "Placement_High", "Placement_Mid_CrossDie"]:
                tr = c3_idx.get((s, pname, wl, ovl))
                if tr is not None and tr["launch_rc"] == 0:
                    # Cycle-normalized throughput (T / f_sm) so DVFS doesn't confound placement
                    tp_cyc = float(np.mean([tr["throughput"][g] / max(1.0, tr["sm_clock_mhz"][g]) for g in range(4)]))
                    vals.append(tp_cyc)
            if len(vals) >= 2:
                out.append(100.0 * (max(vals) - min(vals)) / max(1e-12, max(vals)))
        return out

    # Sub-test 3A: Wave-normalized 2-CTA vs 1-CTA excess efficiency drop across splits relative to 152+0
    def cta2_vs_cta1_excess_seeds(cfg_name, ovl):
        out = []
        for s in seeds:
            b1 = c3_idx.get((s, "152+0", "W_1cta", False))
            b2 = c3_idx.get((s, "152+0", "W_2cta", False))
            t1 = c3_idx.get((s, cfg_name, "W_1cta", ovl))
            t2 = c3_idx.get((s, cfg_name, "W_2cta", ovl))
            if not all([b1, b2, t1, t2]) or any(x["launch_rc"] != 0 for x in [b1, b2, t1, t2]):
                continue
            sc = t1["s_comp"]
            wf1 = c3_summary[f"{cfg_name}__W_1cta__{'ovl' if ovl else 'iso'}"]["wave_factor"]
            wf2 = c3_summary[f"{cfg_name}__W_2cta__{'ovl' if ovl else 'iso'}"]["wave_factor"]
            wf1_b = c3_summary["152+0__W_1cta__iso"]["wave_factor"]
            wf2_b = c3_summary["152+0__W_2cta__iso"]["wave_factor"]
            # Per-SM normalized cycle efficiency relative to 152+0
            eff1 = (np.mean(t1["throughput"]) * wf1 / sc) / (np.mean(b1["throughput"]) * wf1_b / 152.0)
            eff2 = (np.mean(t2["throughput"]) * wf2 / sc) / (np.mean(b2["throughput"]) * wf2_b / 152.0)
            # Excess degradation of 2-CTA over 1-CTA (percentage points: positive if 2-CTA degrades more than 1-CTA)
            out.append(100.0 * (eff1 - eff2))
        return out

    place_diffs = {}
    for wl in ["W_uniform", "W_1cta", "W_2cta"]:
        for ovl in [False, True]:
            d = placement_diff_seeds(wl, ovl)
            if d:
                place_diffs[f"3B_{wl}_{'ovl' if ovl else 'iso'}"] = stats_5seed(d)

    cta_excess_diffs = {}
    for cfg in ["144+8", "136+16", "128+24", "120+32", "80+72", "76+76", "Placement_Low", "Placement_High", "Placement_Mid_CrossDie"]:
        for ovl in [False, True]:
            d = cta2_vs_cta1_excess_seeds(cfg, ovl)
            if d:
                cta_excess_diffs[f"{cfg}_{'ovl' if ovl else 'iso'}"] = stats_5seed(d)

    max_place_name = max(place_diffs.keys(), key=lambda k: place_diffs[k]["median"]) if place_diffs else None
    max_place_stat = place_diffs[max_place_name] if max_place_name else stats_5seed([0.0] * 5)

    all_gc_excess = dict(place_diffs)
    for k, v in cta_excess_diffs.items():
        all_gc_excess["2cta_vs_1cta_" + k] = v
    max_gc_exc_name = max(all_gc_excess.keys(), key=lambda k: abs(all_gc_excess[k]["median"])) if all_gc_excess else None
    # Use max positive excess (or placement diff) for gc_2cta_placement_excess_diff_pct
    max_gc_pos_name = max(all_gc_excess.keys(), key=lambda k: all_gc_excess[k]["median"]) if all_gc_excess else None
    max_gc_exc_stat = all_gc_excess[max_gc_pos_name] if max_gc_pos_name else stats_5seed([0.0] * 5)

    ch3["summary"] = c3_summary
    ch3["placement_divergences_3B"] = place_diffs
    ch3["cta2_vs_cta1_wave_norm_excess"] = cta_excess_diffs
    with open(os.path.join(ART_DIR, "ch3_green_context.json"), "w") as f:
        json.dump(ch3, f, indent=2)

    # ------------------------------------------------------------------
    # 4. Channel 4 (Sustained >=6.5s DVFS & Power Coupling)
    # ------------------------------------------------------------------
    with open(os.path.join(ART_DIR, "ch4_dvfs_steady_state.json")) as f:
        ch4 = json.load(f)

    c4_idx = {}
    for tr in ch4["trials"]:
        c4_idx[(tr["seed"], tr["precision"], tr["ce_mode"])] = tr

    ch4_summary = {}
    droop_by_prec = {}
    gap_by_prec = {}
    max_power_all = 0.0
    for prec in ["BF16", "FP8", "NVFP4"]:
        wall_s, cyc_s, droop_s, gap_s, pwr_iso_s, pwr_ovl_s, max_pwr_s, clk_iso_s, clk_ovl_s, thr_iso_s, thr_ovl_s, slope_ovl_s, nvl_s = ([] for _ in range(13))
        for s in seeds:
            iso = c4_idx.get((s, prec, "CE_0pct"))
            ovl = c4_idx.get((s, prec, "CE_100pct"))
            if iso is None or ovl is None:
                continue
            sw_g, sc_g, dr_g, gp_g = [], [], [], []
            for g in range(4):
                t_i, t_o = iso["ms_per_gemm"][g], ovl["ms_per_gemm"][g]
                f_i, f_o = max(1.0, iso["sm_clock_mhz"][g]), max(1.0, ovl["sm_clock_mhz"][g])
                sw = 100.0 * (t_o / t_i - 1.0)
                sc = 100.0 * ((t_o * f_o) / (t_i * f_i) - 1.0)
                dr = 100.0 * (1.0 - f_o / f_i)
                sw_g.append(sw); sc_g.append(sc); dr_g.append(dr); gp_g.append(sw - sc)
                max_power_all = max(max_power_all, iso["max_power_w"][g], ovl["max_power_w"][g])
            wall_s.append(float(np.mean(sw_g)))
            cyc_s.append(float(np.mean(sc_g)))
            droop_s.append(float(np.mean(dr_g)))
            gap_s.append(float(np.mean(gp_g)))
            pwr_iso_s.append(float(np.mean(iso["power_w"])))
            pwr_ovl_s.append(float(np.mean(ovl["power_w"])))
            max_pwr_s.append(float(np.max(ovl["max_power_w"])))
            clk_iso_s.append(float(np.mean(iso["sm_clock_mhz"])))
            clk_ovl_s.append(float(np.mean(ovl["sm_clock_mhz"])))
            thr_iso_s.append(float(np.mean(iso["throttle_frac"])))
            thr_ovl_s.append(float(np.mean(ovl["throttle_frac"])))
            slope_ovl_s.append(float(np.mean(ovl["temp_slope_c_per_s"])))
            nvl_s.append(float(np.mean(ovl["nvl_bw_gbs"])))
        ch4_summary[prec] = {
            "slowdown_wall_pct": stats_5seed(wall_s),
            "slowdown_cycle_pct": stats_5seed(cyc_s),
            "clock_droop_pct": stats_5seed(droop_s),
            "wall_minus_cycle_gap_pct": stats_5seed(gap_s),
            "power_iso_w": stats_5seed(pwr_iso_s),
            "power_ovl_w": stats_5seed(pwr_ovl_s),
            "max_power_ovl_w": stats_5seed(max_pwr_s),
            "sm_clock_iso_mhz": stats_5seed(clk_iso_s),
            "sm_clock_ovl_mhz": stats_5seed(clk_ovl_s),
            "throttle_frac_iso": stats_5seed(thr_iso_s),
            "throttle_frac_ovl": stats_5seed(thr_ovl_s),
            "temp_slope_ovl_c_per_s": stats_5seed(slope_ovl_s),
            "nvl_bw_gbs": stats_5seed(nvl_s),
        }
        droop_by_prec[prec] = ch4_summary[prec]["clock_droop_pct"]
        gap_by_prec[prec] = ch4_summary[prec]["wall_minus_cycle_gap_pct"]

    ch4["summary"] = ch4_summary
    with open(os.path.join(ART_DIR, "ch4_dvfs_steady_state.json"), "w") as f:
        json.dump(ch4, f, indent=2)

    max_droop_prec = max(droop_by_prec.keys(), key=lambda p: droop_by_prec[p]["median"])
    max_droop_stat = droop_by_prec[max_droop_prec]
    max_gap_prec = max(gap_by_prec.keys(), key=lambda p: gap_by_prec[p]["median"])
    max_gap_stat = gap_by_prec[max_gap_prec]

    # ------------------------------------------------------------------
    # 5. Primary Composite Falsification Ratio & ALL 21 Metric Keys
    # ------------------------------------------------------------------
    r_l2 = l2_res_stat["median"] / 3.0
    r_exc = max_exc_stat["median"] / 5.0
    r_gc = max_gc_exc_stat["median"] / 3.0
    r_dvfs = max_droop_stat["median"] / 1.5
    pfr = max(r_l2, r_exc, r_gc, r_dvfs)

    # Per-seed primary falsification ratio
    pfr_per_seed = []
    for i in range(len(seeds)):
        pfr_per_seed.append(round(max(
            l2_res_stat["per_seed"][i] / 3.0,
            max_exc_stat["per_seed"][i] / 5.0,
            max_gc_exc_stat["per_seed"][i] / 3.0,
            max_droop_stat["per_seed"][i] / 1.5,
        ), 4))

    # Supporting channels (ratio > 1.0) min signal_to_iqr; if none > 1.0, min across all 4 channels
    chan_ratios = [
        ("l2_resident", r_l2, l2_res_stat["signal_to_iqr"]),
        ("hbm_nvfp4_excess", r_exc, max_exc_stat["signal_to_iqr"]),
        ("gc_2cta_placement", r_gc, max_gc_exc_stat["signal_to_iqr"]),
        ("dvfs_droop", r_dvfs, max_droop_stat["signal_to_iqr"]),
    ]
    supp_s2i = [s2i for (_, r, s2i) in chan_ratios if r > 1.0]
    min_s2i = min(supp_s2i) if supp_s2i else min(s2i for (_, _, s2i) in chan_ratios)

    validity_gates = {
        "probe0_sm_count_eq_152": (p0["probe0_sm_count"] == 152),
        "probe0_nv18_ce_bidir_ge_1200": (p0["probe0_nv18_ce_bidir_peak_gbs"] >= 1200.0),
        "l2_residency_bw_ratio_ge_1_4": (l2_residency_ratio >= 1.4),
        "l2_residency_bw_ratio_measured": round(l2_residency_ratio, 4),
        "ah4_launch_artifact_le_3_0": (ah4_stat["median"] <= 3.0),
    }

    metrics = {
        "primary_falsification_ratio": round(pfr, 4),
        "probe0_sm_count": p0["probe0_sm_count"],
        "probe0_l2_cache_mb": round(p0["probe0_l2_cache_mb"], 4),
        "probe0_hbm_peak_rw50_gbs": round(p0["probe0_hbm_peak_rw50_gbs"], 4),
        "probe0_nv18_ce_bidir_peak_gbs": round(p0["probe0_nv18_ce_bidir_peak_gbs"], 4),
        "probe0_nv18_sm_p2p_bidir_peak_gbs": round(p0["probe0_nv18_sm_p2p_bidir_peak_gbs"], 4),
        "probe0_nvls_supported": p0["probe0_nvls_supported"],
        "probe0_sm_topology_latency_gap_pct": round(p0["probe0_sm_topology_latency_gap_pct"], 4),
        "l2_resident_ce100_cycle_slowdown_pct": l2_res_stat["median"],
        "max_hbm_nvfp4_excess_slowdown_pct": max_exc_stat["median"],
        "min_hbm_nvfp4_excess_slowdown_pct": min_exc_stat["median"],
        "nvfp4_m256_ce100_cycle_slowdown_pct": nvfp4_m256_ce_stat["median"],
        "bf16_m4096_ce100_cycle_slowdown_pct": bf16_m4096_ce_stat["median"],
        "ce_vs_sm_nccl_nvfp4_m256_diff_pct": ce_vs_sm_stat["median"],
        "hbm_aggregate_efficiency_ce100": round(hbm_agg_eff, 4),
        "ah4_graph_vs_eager_diff_pct": ah4_stat["median"],
        "gc_2cta_placement_excess_diff_pct": max_gc_exc_stat["median"],
        "gc_low_vs_high_sm_diff_pct": max_place_stat["median"],
        "dvfs_sustained_clock_droop_pct": max_droop_stat["median"],
        "dvfs_max_power_w": round(max_power_all, 2),
        "dvfs_wall_vs_cycle_gap_pct": max_gap_stat["median"],
        "min_channel_signal_to_iqr": round(min_s2i, 4),
    }

    summary = {
        "metrics": metrics,
        "per_seed_primary_falsification_ratio": [
            {"seed": s, "score": pfr_per_seed[i]} for i, s in enumerate(seeds)
        ],
        "channel_ratios": {
            "l2_resident_ratio": round(r_l2, 4),
            "hbm_nvfp4_excess_ratio": round(r_exc, 4),
            "gc_2cta_placement_ratio": round(r_gc, 4),
            "dvfs_droop_ratio": round(r_dvfs, 4),
        },
        "driving_sources": {
            "l2_resident_driver": "16MB" if l2_16_stat["median"] >= l2_32_stat["median"] else "32MB",
            "max_hbm_nvfp4_excess_driver": max_exc_name,
            "min_hbm_nvfp4_excess_driver": min_exc_name,
            "ce_vs_sm_comparison_key": sm_key,
            "gc_placement_driver": max_place_name,
            "gc_2cta_placement_excess_driver": max_gc_pos_name,
            "dvfs_clock_droop_driver": max_droop_prec,
            "dvfs_wall_vs_cycle_gap_driver": max_gap_prec,
        },
        "detailed_stats": {
            "l2_16mb_ce100": l2_16_stat,
            "l2_32mb_ce100": l2_32_stat,
            "max_hbm_nvfp4_excess": max_exc_stat,
            "nvfp4_m256_ce100": nvfp4_m256_ce_stat,
            "bf16_m4096_ce100": bf16_m4096_ce_stat,
            "ce_vs_sm_nccl_nvfp4_m256": ce_vs_sm_stat,
            "ah4_graph_vs_eager_diff": ah4_stat,
            "gc_low_vs_high_sm_diff": max_place_stat,
            "gc_2cta_placement_excess_diff": max_gc_exc_stat,
            "dvfs_sustained_clock_droop": max_droop_stat,
            "dvfs_wall_vs_cycle_gap": max_gap_stat,
        },
        "validity_gates": validity_gates,
    }

    with open(os.path.join(ART_DIR, "pilot_summary_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["metrics"], indent=2))
    print("Validity gates:", json.dumps(validity_gates))


if __name__ == "__main__":
    main()
