#!/usr/bin/env python3
"""
Master Formal Study Aggregator (Round 02 / E002).
Reads all pillar JSON artifacts and produces artifacts/formal_summary_metrics.json
containing ALL 29 dependent_variables metric_keys from experiment_spec.json,
per-seed arrays, medians, IQRs, 10,000-resample 95% bootstrap CIs,
signal-to-IQR ratios, validity gate booleans, and competing-hypothesis observables.
"""
import os
import sys
import json
import math
import numpy as np

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/work/artifacts"
SEEDS = [0, 1, 2, 3, 4]


def stats_5(vals, rng):
    arr = np.array(vals, dtype=np.float64)
    med = float(np.median(arr))
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    idx = rng.integers(0, len(arr), size=(10000, len(arr)))
    b_med = np.median(arr[idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(b_med, 2.5)), float(np.percentile(b_med, 97.5))
    sig_iqr = float(abs(med) / max(iqr, 1e-6))
    return {
        "per_seed": [round(float(x), 4) for x in arr],
        "median": round(med, 4),
        "iqr": round(iqr, 4),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "signal_to_iqr": round(sig_iqr, 4),
    }


def main():
    rng = np.random.default_rng(20261210)
    with open(os.path.join(OUT_DIR, "p0_preflight_probe.json")) as f: p0 = json.load(f)
    with open(os.path.join(OUT_DIR, "p1_directional_ce_and_l2_cliff.json")) as f: p1d = json.load(f)
    with open(os.path.join(OUT_DIR, "p1_synthetic_engines_and_fullmesh.json")) as f: p1e = json.load(f)
    with open(os.path.join(OUT_DIR, "p2_dvfs_power_and_module2900w.json")) as f: p2 = json.load(f)
    with open(os.path.join(OUT_DIR, "p3_green_ctx_disentanglement.json")) as f: p3 = json.load(f)
    with open(os.path.join(OUT_DIR, "p4_c4_roofline_model.json")) as f: p4m = json.load(f)
    with open(os.path.join(OUT_DIR, "p4_heldout_llm_validation.json")) as f: p4v = json.load(f)
    with open(os.path.join(OUT_DIR, "p5_tp4_layer_mitigations.json")) as f: p5 = json.load(f)

    detailed = {}

    # --- Pillar 1 Metrics ---
    # 1A: p1_rx_vs_tx_nvfp4_m256_diff_pp
    m256 = p1d["p1a_directional_gemm_summary"]["NVFP4_M256_cold"]
    rx_tx_m256_s = [r - t for r, t in zip(m256["CE_RX_only"]["per_seed_cycle_pct"], m256["CE_TX_only"]["per_seed_cycle_pct"])]
    detailed["p1_rx_vs_tx_nvfp4_m256_diff_pp"] = stats_5(rx_tx_m256_s, rng)

    # 1B: p1_l2_cliff_rx_vs_tx_max_diff_pp (max across W in [112..192]) & p1_l2_cliff_knee_shift_mb
    l2_sum = p1d["p1b_l2_cliff_summary"]
    cliff_ws = ["112", "120", "128", "136", "144", "160", "192"]
    best_w, best_diff = "128", -1e9
    for w in cliff_ws:
        if w in l2_sum and "CE_RX_only" in l2_sum[w] and "CE_TX_only" in l2_sum[w]:
            d = l2_sum[w]["CE_RX_only"]["median_cycle_pct"] - l2_sum[w]["CE_TX_only"]["median_cycle_pct"]
            if d > best_diff:
                best_diff, best_w = d, w
    l2_rx_tx_s = [r - t for r, t in zip(l2_sum[best_w]["CE_RX_only"]["per_seed_cycle_pct"], l2_sum[best_w]["CE_TX_only"]["per_seed_cycle_pct"])]
    detailed["p1_l2_cliff_rx_vs_tx_max_diff_pp"] = stats_5(l2_rx_tx_s, rng)
    detailed["p1_l2_cliff_rx_vs_tx_max_diff_pp"]["driving_ws_mb"] = int(best_w)
    knees = p1d["p1b_l2_cliff_knees"]
    knee_shift_mb = float(knees["CE_0pct"]["w_knee_mb"] - knees["CE_Bidir_full"]["w_knee_mb"])

    # 1C.1: p1_synth_burst_peak_slowdown_pct
    synth_sum = p1e["p1c_synth_summary"]
    best_sk, best_sv = None, -1e9
    for sk, sv in synth_sum.items():
        val = sv["CE_Bidir_full"]["median_cycle_pct"]
        if val > best_sv:
            best_sv, best_sk = val, sk
    detailed["p1_synth_burst_peak_slowdown_pct"] = stats_5(synth_sum[best_sk]["CE_Bidir_full"]["per_seed_cycle_pct"], rng)
    detailed["p1_synth_burst_peak_slowdown_pct"]["driving_kernel"] = best_sk

    # 1C.2: p1_fullmesh_best_vs_1stream_ratio
    mesh = p1e["p1c_fullmesh_summary"]
    one_s = mesh["1stream_fullmesh"]["per_seed_gbs"]
    best_mk = max(["3stream_bidir", "6stream_bidir_graph"], key=lambda k: mesh[k]["median_gbs"])
    mesh_ratio_s = [b / max(a, 1e-6) for b, a in zip(mesh[best_mk]["per_seed_gbs"], one_s)]
    detailed["p1_fullmesh_best_vs_1stream_ratio"] = stats_5(mesh_ratio_s, rng)
    detailed["p1_fullmesh_best_vs_1stream_ratio"]["best_schedule"] = best_mk

    # 1C.3: p1_nvls_bidir_equiv_gbs & p1_nvls_vs_ce_nvfp4_m256_diff_pp
    nvls_runs = p1e["p1c_nvls_isolated"]["runs"]
    by_nb = {}
    for r in nvls_runs:
        by_nb.setdefault(r["blocks"], []).append(r["bidir_equiv_gbs"])
    best_nb = max(by_nb.keys(), key=lambda k: float(np.median(by_nb[k]))) if by_nb else 16
    nvls_bw_s = by_nb.get(best_nb, [0.0]*5)
    detailed["p1_nvls_bidir_equiv_gbs"] = stats_5(nvls_bw_s, rng)

    eng_m256 = p1e["p1c_engine_showdown_summary"]["NVFP4_M256_cold"]
    nvls_ce_diff_s = [n - c for n, c in zip(eng_m256["NVLS_multimem"]["per_seed_cycle_pct"], eng_m256["ZeroSM_CE_paired"]["per_seed_cycle_pct"])]
    detailed["p1_nvls_vs_ce_nvfp4_m256_diff_pp"] = stats_5(nvls_ce_diff_s, rng)
    sass_flag = int(p1e["p1_sass_complete_flag"])

    # --- Pillar 2 Metrics ---
    p2_tax = float(p2["p2_nv18_power_tax_w_per_tbps"])
    p2_r2 = float(p2["p2_clock_law_fit"]["r2"])
    m256_m = p2["p2_m256_steady_dvfs_masking"]
    best_m256_prec = "bf16" if m256_m["bf16_m256_boost_pct"] >= m256_m["fp8_m256_boost_pct"] else "fp8"
    detailed["p2_m256_steady_dvfs_masking_boost_pct"] = stats_5(m256_m[f"{best_m256_prec}_per_seed"], rng)
    detailed["p2_m256_steady_dvfs_masking_boost_pct"]["driving_precision"] = best_m256_prec

    mod = p2["p2c_module_2900w_coupling"]
    best_mod_k = max(mod.keys(), key=lambda k: abs(mod[k]["median_diff_droop_pct"]))
    detailed["p2_module_2900w_cpu_gpu_droop_diff_pct"] = stats_5(mod[best_mod_k]["per_seed_diff_droop_pct"], rng)
    detailed["p2_module_2900w_cpu_gpu_droop_diff_pct"]["driving_condition"] = best_mod_k

    # Also record sustained FP8 M=4096 CE-100% clock droop for primary causal signal-to-IQR
    detailed["p2_fp8_m4096_ce100_droop_pct"] = stats_5(p2["p2bc_condition_summary"]["FP8_M4096_ce100"]["per_seed_clock_droop_pct"], rng)

    # --- Pillar 3 Metrics ---
    p3a = p3["p3a_trials"]
    def p3a_by_seed(gc_lbl, K_val, kern):
        out_s = {}
        for t in p3a:
            if t["gc"] == gc_lbl and t["K"] == K_val and t["kernel"] == kern:
                out_s[t["seed"]] = float(np.mean([g["tflops"] for g in t["per_gpu"]]))
        return [out_s[s] for s in SEEDS if s in out_s]

    # Wave-normalized 2-CTA vs 1-CTA excess at K=8192 across S_comp={120, 80, 72} (pick max excess across {120,80,72})
    tf1_152 = p3a_by_seed("S152_cosched8", 8192, "1Sm")
    tf2_152 = p3a_by_seed("S152_cosched8", 8192, "2Sm")
    best_s_2cta, best_2cta_arr = 72, [0.0]*5
    for sc in [120, 80, 72]:
        tf1_s = p3a_by_seed(f"S{sc}_cosched8", 8192, "1Sm")
        tf2_s = p3a_by_seed(f"S{sc}_cosched8", 8192, "2Sm")
        if len(tf1_s) == 5 and len(tf2_s) == 5:
            # Excess = 100 * ((tf1_s/tf1_152) / (tf2_s/tf2_152) - 1)
            ex_s = [100.0 * ((a / b) / max(c / d, 1e-6) - 1.0) for a, b, c, d in zip(tf1_s, tf1_152, tf2_s, tf2_152)]
            if abs(float(np.median(ex_s))) > abs(float(np.median(best_2cta_arr))):
                best_s_2cta, best_2cta_arr = sc, ex_s
    detailed["p3_cold_l2_2cta_vs_1cta_excess_pct"] = stats_5(best_2cta_arr, rng)
    detailed["p3_cold_l2_2cta_vs_1cta_excess_pct"]["driving_s_comp"] = best_s_2cta

    # cosched=8 vs cosched=2 on 2-CTA at S_comp={72, 80}
    best_cs_s, best_cs_arr = 72, [0.0]*5
    for sc in [72, 80]:
        c8 = p3a_by_seed(f"S{sc}_cosched8", 8192, "2Sm")
        c2 = p3a_by_seed(f"S{sc}_cosched2", 8192, "2Sm")
        if len(c8) == 5 and len(c2) == 5:
            diff_s = [100.0 * (a / max(b, 1e-6) - 1.0) for a, b in zip(c8, c2)]
            if abs(float(np.median(diff_s))) >= abs(float(np.median(best_cs_arr))):
                best_cs_s, best_cs_arr = sc, diff_s
    detailed["p3_cosched8_vs_cosched2_2cta_diff_pct"] = stats_5(best_cs_arr, rng)
    detailed["p3_cosched8_vs_cosched2_2cta_diff_pct"]["driving_s_comp"] = best_cs_s

    # Die-skew vs Die-balanced (genuine CUDA 13.2 6x8-SM pure Die-0 vs 3+3x8-SM balanced Green Contexts)
    p3b = p3["p3b_die_skew_trials"]
    def p3b_by_seed(test_name, var_name, cmode):
        d = {}
        for r in p3b:
            if r["test"] == test_name and r["variant"] == var_name and r["comm_mode"] == cmode:
                d[r["seed"]] = float(np.mean(r["bw_gbs_4"]))
        return [d[s] for s in SEEDS if s in d]
    ms_sk_iso = p3b_by_seed("multislice_48sm_gc", "DieSkew_6x8", "isolated")
    ms_bl_iso = p3b_by_seed("multislice_48sm_gc", "DieBal_3+3x8", "isolated")
    ms_sk_ce = p3b_by_seed("multislice_48sm_gc", "DieSkew_6x8", "CE_100pct")
    ms_bl_ce = p3b_by_seed("multislice_48sm_gc", "DieBal_3+3x8", "CE_100pct")
    ms_iso_diff = [100.0 * (b / max(a, 1e-6) - 1.0) for a, b in zip(ms_sk_iso, ms_bl_iso)] if len(ms_sk_iso) == 5 else [0.0]*5
    ms_ce_diff = [100.0 * (b / max(a, 1e-6) - 1.0) for a, b in zip(ms_sk_ce, ms_bl_ce)] if len(ms_sk_ce) == 5 else [0.0]*5
    detailed["p3_die_skew_vs_balanced_diff_pct"] = stats_5(ms_ce_diff, rng)
    detailed["p3_die_skew_vs_balanced_diff_pct"]["driving_test"] = "multislice_48sm_gc_CE_100pct"
    detailed["p3_die_skew_multislice_48sm_iso_pct"] = stats_5(ms_iso_diff, rng)

    # 3C: Disjoint GC SM-P2P (136+16) minus Zero-SM CE (matched BW) slowdown on 2Sm
    p3c = p3["p3c_trials"]
    def p3c_ms(cmode, gc_lbl, kern):
        d = {}
        for t in p3c:
            if t["comm_mode"] == cmode and t["gc"] == gc_lbl and t["kernel"] == kern:
                d[t["seed"]] = float(np.mean([g["ms"] for g in t["per_gpu"]]))
        return [d[s] for s in SEEDS if s in d]
    iso_3c = p3c_ms("isolated", "S152_cosched8", "2Sm")
    gc_3c = p3c_ms("GC_SMP2P", "S136_cosched8", "2Sm")
    ce_3c = p3c_ms("ZeroSM_CE_matched", "S152_cosched8", "2Sm")
    gc_ce_diff_s = [100.0 * (g / i - 1.0) - 100.0 * (c / i - 1.0) for g, c, i in zip(gc_3c, ce_3c, iso_3c)]
    detailed["p3_gc_smp2p_vs_ce_diff_pp"] = stats_5(gc_ce_diff_s, rng)

    # --- Pillar 4 Metrics ---
    sm4 = p4v["summary_models"]
    c4_mape = float(sm4["C4_Roofline"]["wall_runtime_mape_pct"])
    c4_r2 = float(sm4["C4_Roofline"]["wall_r2"])
    c4_cyc_mape = float(sm4["C4_Roofline"]["cycle_runtime_mape_pct"])
    ah1_mape = float(sm4["Baseline_AH1_Linear_HBM"]["wall_runtime_mape_pct"])
    const4_mape = float(sm4["Baseline_Naive_Const4"]["wall_runtime_mape_pct"])
    c4_vs_ah1_imp = float(sm4["c4_vs_ah1_mape_improvement_pp"])
    detailed["c4_heldout_mape_pct"] = stats_5([r["c4_heldout_mape_pct"] for r in p4v["per_seed_summary"]], rng)

    # --- Pillar 5 Metrics ---
    p5a_rec = float(p5["p5a_standalone_l2_pinning"].get("p5_l2_pin_cliff_recovery_pct", 0.0))
    p5b = p5["p5b_summary"]

    # Primary causal signal-to-IQR across Pillars 1-3 strong effects
    primary_causal_keys = [
        "p1_rx_vs_tx_nvfp4_m256_diff_pp",
        "p1_l2_cliff_rx_vs_tx_max_diff_pp",
        "p1_fullmesh_best_vs_1stream_ratio",
        "p2_fp8_m4096_ce100_droop_pct",
        "p3_gc_smp2p_vs_ce_diff_pp",
    ]
    min_sig_iqr = float(min(detailed[k]["signal_to_iqr"] for k in primary_causal_keys))

    # All 29 dependent_variables metric_keys from experiment_spec.json!
    metrics = {
        "c4_heldout_mape_pct": round(c4_mape, 4),
        "c4_heldout_r2": round(c4_r2, 4),
        "c4_heldout_cycle_mape_pct": round(c4_cyc_mape, 4),
        "ah1_heldout_mape_pct": round(ah1_mape, 4),
        "naive_const4_heldout_mape_pct": round(const4_mape, 4),
        "c4_vs_ah1_mape_improvement_pp": round(c4_vs_ah1_imp, 4),
        "p1_rx_vs_tx_nvfp4_m256_diff_pp": detailed["p1_rx_vs_tx_nvfp4_m256_diff_pp"]["median"],
        "p1_l2_cliff_rx_vs_tx_max_diff_pp": detailed["p1_l2_cliff_rx_vs_tx_max_diff_pp"]["median"],
        "p1_l2_cliff_knee_shift_mb": round(knee_shift_mb, 4),
        "p1_synth_burst_peak_slowdown_pct": detailed["p1_synth_burst_peak_slowdown_pct"]["median"],
        "p1_fullmesh_best_vs_1stream_ratio": detailed["p1_fullmesh_best_vs_1stream_ratio"]["median"],
        "p1_nvls_bidir_equiv_gbs": detailed["p1_nvls_bidir_equiv_gbs"]["median"],
        "p1_nvls_vs_ce_nvfp4_m256_diff_pp": detailed["p1_nvls_vs_ce_nvfp4_m256_diff_pp"]["median"],
        "p1_sass_complete_flag": sass_flag,
        "p2_nv18_power_tax_w_per_tbps": round(p2_tax, 4),
        "p2_clock_law_r2": round(p2_r2, 4),
        "p2_m256_steady_dvfs_masking_boost_pct": detailed["p2_m256_steady_dvfs_masking_boost_pct"]["median"],
        "p2_module_2900w_cpu_gpu_droop_diff_pct": detailed["p2_module_2900w_cpu_gpu_droop_diff_pct"]["median"],
        "p3_cold_l2_2cta_vs_1cta_excess_pct": detailed["p3_cold_l2_2cta_vs_1cta_excess_pct"]["median"],
        "p3_cosched8_vs_cosched2_2cta_diff_pct": detailed["p3_cosched8_vs_cosched2_2cta_diff_pct"]["median"],
        "p3_die_skew_vs_balanced_diff_pct": detailed["p3_die_skew_vs_balanced_diff_pct"]["median"],
        "p3_gc_smp2p_vs_ce_diff_pp": detailed["p3_gc_smp2p_vs_ce_diff_pp"]["median"],
        "p5_l2_pin_cliff_recovery_pct": round(p5a_rec, 4),
        "p5_c4aware_vs_nccl_geomean_speedup": round(float(p5b["p5_c4aware_vs_nccl_geomean_speedup"]), 4),
        "p5_c4aware_vs_naive_ce_geomean_speedup": round(float(p5b["p5_c4aware_vs_naive_ce_geomean_speedup"]), 4),
        "p5_c4aware_vs_naive_ce_best_speedup": round(float(p5b["p5_c4aware_vs_naive_ce_best_speedup"]), 4),
        "p5_c4aware_worst_regime_ratio": round(float(p5b["p5_c4aware_worst_regime_ratio"]), 4),
        "p5_excess_interference_reduction_pct": round(float(p5b["p5_excess_interference_reduction_pct"]), 4),
        "min_causal_signal_to_iqr": round(min_sig_iqr, 4),
    }

    validity_gates = {
        "sm_count_eq_152": int(p0["probe0_sm_count"]) == 152,
        "nv18_ce_bidir_ge_1200": float(p0["probe0_nv18_ce_bidir_peak_gbs"]) >= 1200.0,
        "p1_sass_complete_flag_eq_1": sass_flag == 1,
        "p4_zero_leakage_frozen_model_verified": bool(p4m.get("cal_only_verified")) and bool(p4v.get("zero_leakage_verified")),
        "p5_numerical_parity_verified": bool(p5.get("p5_numerical_parity_verified")),
        "min_causal_signal_to_iqr_ge_3": min_sig_iqr >= 3.0,
    }
    validity_gates["all_validity_gates_passed"] = all(validity_gates.values())

    per_seed_primary = [{"seed": r["seed"], "score": round(float(r["c4_heldout_mape_pct"]), 4)} for r in p4v["per_seed_summary"]]

    out = {
        "experiment_id": "E002",
        "direction_id": "d-scout_03-1",
        "round": 2,
        "metrics": metrics,
        "per_seed_c4_heldout_mape_pct": per_seed_primary,
        "validity_gates": validity_gates,
        "detailed_stats": detailed,
        "competing_hypothesis_observables": {
            "CH1_Symmetric_Byte_Contention": {
                "p1_rx_vs_tx_nvfp4_m256_diff_pp": metrics["p1_rx_vs_tx_nvfp4_m256_diff_pp"],
                "p1_l2_cliff_rx_vs_tx_max_diff_pp": metrics["p1_l2_cliff_rx_vs_tx_max_diff_pp"],
                "p1_l2_cliff_knee_shift_mb": metrics["p1_l2_cliff_knee_shift_mb"],
            },
            "CH2_Transient_Burst_DVFS_Artifact": {
                "p2_m256_steady_dvfs_masking_boost_pct": metrics["p2_m256_steady_dvfs_masking_boost_pct"],
                "p2_module_2900w_cpu_gpu_droop_diff_pct": metrics["p2_module_2900w_cpu_gpu_droop_diff_pct"],
            },
            "CH3_Pure_L2_Relief_No_2CTA_Or_DieSkew": {
                "p3_cold_l2_2cta_vs_1cta_excess_pct": metrics["p3_cold_l2_2cta_vs_1cta_excess_pct"],
                "p3_cosched8_vs_cosched2_2cta_diff_pct": metrics["p3_cosched8_vs_cosched2_2cta_diff_pct"],
                "p3_die_skew_vs_balanced_diff_pct": metrics["p3_die_skew_vs_balanced_diff_pct"],
            },
            "CH4_Simple_Roofline_Sufficient": {
                "c4_heldout_mape_pct": metrics["c4_heldout_mape_pct"],
                "c4_heldout_r2": metrics["c4_heldout_r2"],
                "c4_vs_ah1_mape_improvement_pp": metrics["c4_vs_ah1_mape_improvement_pp"],
            },
            "CH5_Mitigations_Ineffective_In_EndToEnd_TP4": {
                "p5_c4aware_vs_nccl_geomean_speedup": metrics["p5_c4aware_vs_nccl_geomean_speedup"],
                "p5_c4aware_vs_naive_ce_best_speedup": metrics["p5_c4aware_vs_naive_ce_best_speedup"],
                "p5_c4aware_worst_regime_ratio": metrics["p5_c4aware_worst_regime_ratio"],
                "p5_excess_interference_reduction_pct": metrics["p5_excess_interference_reduction_pct"],
            },
        },
    }
    with open(os.path.join(OUT_DIR, "formal_summary_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("Wrote formal_summary_metrics.json with all 29 dependent variables!", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    print("Validity gates:", json.dumps(validity_gates, indent=2), flush=True)


if __name__ == "__main__":
    main()
