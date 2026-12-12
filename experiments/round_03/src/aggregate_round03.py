#!/usr/bin/env python3
"""
Round 03 Master Aggregator:
Reads verified Round 03 artifacts:
  - r3a_barrier_free_module2900w.json
  - r3b_nvfp4_perdie_l2_sweep.json
  - r3b_c4_roofline_v2_model.json
  - r3b_heldout_v2_validation.json
  - r3c_tp4_cudagraph_e2e.json
and writes consolidated factual metrics to:
  artifacts/round03_summary_metrics.json
"""
import os
import sys
import json
import numpy as np

ART_DIR = sys.argv[1] if len(sys.argv) > 1 else "."


def main():
    with open(os.path.join(ART_DIR, "r3a_barrier_free_module2900w.json")) as f:
        r3a = json.load(f)
    with open(os.path.join(ART_DIR, "r3b_nvfp4_perdie_l2_sweep.json")) as f:
        r3b_sw = json.load(f)
    with open(os.path.join(ART_DIR, "r3b_c4_roofline_v2_model.json")) as f:
        r3b_m = json.load(f)
    with open(os.path.join(ART_DIR, "r3b_heldout_v2_validation.json")) as f:
        r3b_ev = json.load(f)
    with open(os.path.join(ART_DIR, "r3c_tp4_cudagraph_e2e.json")) as f:
        r3c = json.load(f)

    # Extract concise R3-A barrier-free highlights
    r3a_iso = r3a["coupling_summary"]["FP8_M4096_iso_CPU72"]
    r3a_ce = r3a["coupling_summary"]["FP8_M4096_ce100_CPU72"]

    # Extract concise R3-B synthetic NVFP4 sweep curve at M=1024 and M=4096
    nvfp4_m1024 = []
    nvfp4_m4096 = []
    fp8_ctrl = []
    for row in r3b_sw["sweep_summary"]:
        bd = row["modes"]["CE_Bidir_full"]
        rx = row["modes"]["CE_RX_only"]
        tx = row["modes"]["CE_TX_only"]
        rec = {
            "N": row["N"], "w_mat_mib": row["w_mat_mib"], "iso_tflops": row["iso_tflops_med"],
            "tx_cycle_pct": tx["median_cycle_pct"], "rx_cycle_pct": rx["median_cycle_pct"],
            "bidir_cycle_pct": bd["median_cycle_pct"], "bidir_wall_pct": bd["median_wall_pct"],
        }
        if row["prec"] == "NVFP4" and row["M"] == 1024:
            nvfp4_m1024.append(rec)
        elif row["prec"] == "NVFP4" and row["M"] == 4096:
            nvfp4_m4096.append(rec)
        elif row["prec"] == "FP8" and row["M"] in (1024, 4096):
            fp8_ctrl.append({"M": row["M"], **rec})

    # Extract R3-C parity bounds across all 15 cells
    all_cos = []
    all_max_abs = []
    for pr in r3c["parity_checks"]:
        for sn, pv in pr["parity_by_system"].items():
            all_cos.append(pv["min_cosine_sim"])
            all_max_abs.append(pv["max_abs_err"])

    summary = {
        "schema_version": 1,
        "experiment_id": "E003_round_03",
        "direction_id": "d-scout_03-1",
        "r3a_barrier_free_module2900w": {
            "barrier_free_verified": r3a["barrier_free_verified"],
            "iso_cpu72": {
                "sock0_droop_pct": r3a_iso["median_sock0_droop_pct"],
                "sock0_wall_slowdown_pct": r3a_iso["median_sock0_wall_slowdown_pct"],
                "sock0_delta_power_w_per_gpu": r3a_iso["median_sock0_delta_power_w"],
                "sock0_delta_temp_c": r3a_iso["median_sock0_delta_temp_c"],
                "sock0_sw_power_cap_pct": r3a_iso["median_sock0_sw_power_cap_cpu72_pct"],
                "sock1_droop_pct": r3a_iso["median_sock1_droop_pct"],
                "sock1_wall_slowdown_pct": r3a_iso["median_sock1_wall_slowdown_pct"],
                "sock1_delta_power_w_per_gpu": r3a_iso["median_sock1_delta_power_w"],
                "diff_droop_pct": r3a_iso["median_diff_droop_pct"],
            },
            "ce100_cpu72": {
                "sock0_droop_pct": r3a_ce["median_sock0_droop_pct"],
                "sock0_wall_slowdown_pct": r3a_ce["median_sock0_wall_slowdown_pct"],
                "sock0_delta_power_w_per_gpu": r3a_ce["median_sock0_delta_power_w"],
                "sock0_delta_temp_c": r3a_ce["median_sock0_delta_temp_c"],
                "sock0_sw_power_cap_pct": r3a_ce["median_sock0_sw_power_cap_cpu72_pct"],
                "sock1_droop_pct": r3a_ce["median_sock1_droop_pct"],
                "sock1_wall_slowdown_pct": r3a_ce["median_sock1_wall_slowdown_pct"],
                "sock1_delta_power_w_per_gpu": r3a_ce["median_sock1_delta_power_w"],
                "diff_droop_pct": r3a_ce["median_diff_droop_pct"],
            },
        },
        "r3b_nvfp4_perdie_l2_and_c4v2": {
            "zero_leakage_verified": r3b_ev["zero_leakage_verified"],
            "r_rep01_ablation_bug_fixed": r3b_ev["r_rep01_ablation_bug_fixed"],
            "frozen_v2_sha256": r3b_m["params_sha256"],
            "n_fitted_parameters": r3b_m["n_fitted_parameters"],
            "n_calibration_points": r3b_m["n_calibration_gemm_points"],
            "p_txrx_bidir_norm_factor": r3b_m["constants"]["p_txrx_bidir_norm_factor"],
            "nvfp4_synthetic_sweep_m1024": nvfp4_m1024,
            "nvfp4_synthetic_sweep_m4096": nvfp4_m4096,
            "fp8_2cta_control": fp8_ctrl,
            "heldout_60pt_c4v2": r3b_ev["summary_models"]["C4_Roofline_v2"],
            "heldout_60pt_c4v1": r3b_ev["summary_models"]["C4_Roofline_v1"],
            "heldout_60pt_ah1": r3b_ev["summary_models"]["Baseline_AH1_Linear_HBM"],
            "heldout_60pt_const4": r3b_ev["summary_models"]["Baseline_Naive_Const4"],
            "heldout_60pt_ablations_v2": r3b_ev["summary_models"]["ablations_v2"],
            "heldout_60pt_by_precision_v2": r3b_ev["summary_models"]["by_precision_v2"],
            "bootstrap_95ci_c4v2_mape_pct": r3b_ev["summary_models"]["bootstrap_95ci_c4v2_mape_pct"],
            "bootstrap_95ci_vs_ah1_pp": r3b_ev["summary_models"]["bootstrap_95ci_vs_ah1_pp"],
        },
        "r3c_tp4_cudagraph_e2e": {
            "cudagraph_captured_all_6_systems": r3c["cudagraph_captured_all_6_systems"],
            "fp64_numerical_parity_verified": r3c["fp64_numerical_parity_verified"],
            "parity_min_cosine_sim": float(min(all_cos)),
            "parity_max_cosine_sim": float(max(all_cos)),
            "parity_max_abs_err": float(max(all_max_abs)),
            "monotonic_compute_scaling": r3c["monotonic_compute_scaling"],
            "summary": r3c["summary"],
            "ablations": r3c["ablations"],
        },
    }

    out_path = os.path.join(ART_DIR, "round03_summary_metrics.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Aggregate] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
