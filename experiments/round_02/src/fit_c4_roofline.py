#!/usr/bin/env python3
"""
Pillar 4 — Stage 4.1: STRICT ZERO-LEAKAGE C4-Roofline Parameter Calibration.
Reads ONLY calibration artifacts from Pillars 0-3 (N=8192, K=8192 GEMMs + microbenchmarks):
  - artifacts/p0_preflight_probe.json
  - artifacts/p1_directional_ce_and_l2_cliff.json
  - artifacts/p1_synthetic_engines_and_fullmesh.json
  - artifacts/p2_dvfs_power_and_module2900w.json
  - artifacts/p3_green_ctx_disentanglement.json
NEVER accesses any held-out LLM shape data!
Freezes <= 10 interpretable physical parameters + SHA-256 checksum into:
  artifacts/p4_c4_roofline_model.json
"""
import os
import sys
import json
import math
import hashlib
import datetime
import numpy as np
from scipy.optimize import least_squares

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/work/artifacts"

CALIBRATION_FILES = [
    "p0_preflight_probe.json",
    "p1_directional_ce_and_l2_cliff.json",
    "p1_synthetic_engines_and_fullmesh.json",
    "p2_dvfs_power_and_module2900w.json",
    "p3_green_ctx_disentanglement.json",
]


def predict_c4(obs, params, constants, ablations=None):
    """
    Closed-form Four-Channel Coupled Overlap Model (C4-Roofline).
    obs dict keys (STRICTLY from M0_isolated + target comm rates):
      prec, M, N, K, D_comp_bytes, W_comp_mb, t_iso_ms, f_iso_mhz, P_iso_w,
      B_TX_gbs, B_RX_gbs, S_comp (default 152), is_2cta (default False), die_skew (default 0.0),
      P_cpu_module_w (default 0.0)
    """
    abl = ablations or {}
    B_hbm_peak = constants["B_hbm_peak_gbs"]
    L2_phys = constants["L2_phys_mb"]
    f_max = constants["f_max_mhz"]
    P_cap_gpu = constants["P_cap_gpu_w"]
    P_static = constants["P_static_w"]
    p_TX = constants["p_TX_w_per_tbps"]
    p_RX = constants["p_RX_w_per_tbps"]
    ai_ridge_base = constants["AI_ridge_phys"][obs["prec"]]

    B_TX = float(obs["B_TX_gbs"])
    B_RX = float(obs["B_RX_gbs"])
    B_nvl = B_TX + B_RX
    D_comp = float(obs["D_comp_bytes"])
    t_iso_s = float(obs["t_iso_ms"]) * 1e-3
    B_comp_iso = (D_comp / max(t_iso_s, 1e-9)) / 1e9  # GB/s
    flops = 2.0 * float(obs["M"]) * float(obs["N"]) * float(obs["K"])
    AI = flops / max(D_comp, 1.0)

    # Channel 1: HBM3e + Directional R/W Turnaround & Burst Contention
    s_hbm_roof = max(0.0, B_comp_iso / max(1e-6, B_hbm_peak - B_nvl) - 1.0)
    if abl.get("no_Ch1_dir", False):
        s_ch1 = s_hbm_roof
    else:
        ai_eff = max(1.0, ai_ridge_base * params["r_scale"])
        phi_mem = 1.0 / (1.0 + (AI / ai_eff) ** params["p_ridge"])
        util_hbm = min(1.5, B_comp_iso / max(B_hbm_peak, 1.0))
        dir_term = (params["k_TX"] * (B_TX / B_hbm_peak) + params["k_RX"] * (B_RX / B_hbm_peak))
        s_ch1 = s_hbm_roof + phi_mem * dir_term * (1.0 + params["gamma_burst"] * util_hbm)

    # Channel 2: L2 Capacity-Cliff Eviction
    if abl.get("no_Ch2_L2", False):
        s_ch2 = 0.0
    else:
        W = float(obs.get("W_comp_mb", 512.0))
        L2_eff = L2_phys - params["c_RX"] * (B_RX / 1000.0)
        delta_L2 = constants["delta_L2_mb"]
        h_iso = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (L2_phys - W) / delta_L2))))
        h_ovl = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (L2_eff - W) / delta_L2))))
        s_ch2 = params["eta_L2"] * max(0.0, h_iso - h_ovl)

    # Channel 3: Green Context SM / 2-CTA / Die-Skew Scaling (0 for full 152 SMs)
    S_tot = constants["S_tot"]
    S_comp = int(obs.get("S_comp", S_tot))
    if S_comp >= S_tot or abl.get("no_Ch3_GC", False):
        s_ch3 = 0.0
    else:
        is_2cta = bool(obs.get("is_2cta", False))
        skew = float(obs.get("die_skew", 0.0))
        s_ch3 = (float(S_tot) / float(S_comp)) * (
            1.0 + (constants["delta_2cta"] if (is_2cta and S_comp <= 120) else 0.0)
            + constants["delta_die"] * skew
        ) - 1.0

    s_cycle = (1.0 + s_ch1) * (1.0 + s_ch2) * (1.0 + s_ch3) - 1.0

    # Channel 4: Bidirectional TDP / DVFS Clock Law
    if abl.get("no_Ch4_DVFS", False):
        f_ratio = 1.0
    else:
        P_iso = float(obs["P_iso_w"])
        f_iso = float(obs["f_iso_mhz"])
        P_cpu = float(obs.get("P_cpu_module_w", 0.0))
        dP_nv18 = p_TX * (B_TX / 1000.0) + p_RX * (B_RX / 1000.0)
        P_comp_eff = P_static + max(0.0, P_iso - P_static) / (1.0 + params["lambda_stall"] * max(0.0, s_cycle))
        P_req = P_comp_eff + dP_nv18
        P_cap_eff = min(P_cap_gpu, (2900.0 - P_cpu) / 2.0) if P_cpu > 0 else P_cap_gpu
        if P_req > P_cap_eff:
            f_ratio = (P_cap_eff / P_req) ** (1.0 / params["alpha_droop"])
        elif (f_iso < f_max - 15.0) and (P_req < P_iso):
            f_ratio = min(f_max / max(f_iso, 1.0), (P_iso / max(P_req, 1.0)) ** (1.0 / params["alpha_boost"]))
        else:
            f_ratio = 1.0

    s_wall = (1.0 + s_cycle) / max(f_ratio, 0.2) - 1.0
    return {
        "s_ch1_pct": 100.0 * s_ch1,
        "s_ch2_pct": 100.0 * s_ch2,
        "s_ch3_pct": 100.0 * s_ch3,
        "s_cycle_pct": 100.0 * s_cycle,
        "f_ratio": float(f_ratio),
        "s_wall_pct": 100.0 * s_wall,
    }


def main():
    for fn in CALIBRATION_FILES:
        fp = os.path.join(OUT_DIR, fn)
        assert os.path.exists(fp), f"Missing calibration input: {fp}"

    with open(os.path.join(OUT_DIR, "p0_preflight_probe.json")) as f:
        p0 = json.load(f)
    with open(os.path.join(OUT_DIR, "p1_directional_ce_and_l2_cliff.json")) as f:
        p1 = json.load(f)
    with open(os.path.join(OUT_DIR, "p2_dvfs_power_and_module2900w.json")) as f:
        p2 = json.load(f)
    with open(os.path.join(OUT_DIR, "p3_green_ctx_disentanglement.json")) as f:
        p3 = json.load(f)

    B_hbm_peak = float(p0["probe0_hbm_peak_rw50_gbs"])
    L2_phys = float(p0["probe0_l2_cache_mb"])
    P_static = float(p2["p2a_ce_only_summary"]["CE_0pct"]["median_power_w"])
    tax_tot = float(p2["p2_nv18_power_tax_w_per_tbps"])
    # Split TX/RX power tax proportionally to Pillar 2A idle TX/RX slopes (fallback 50/50)
    tx_s = max(1.0, float(p2.get("p2a_idle_tx_w_per_tbps", tax_tot)))
    rx_s = max(1.0, float(p2.get("p2a_idle_rx_w_per_tbps", tax_tot)))
    p_TX = tax_tot * (2.0 * tx_s / (tx_s + rx_s))
    p_RX = tax_tot * (2.0 * rx_s / (tx_s + rx_s))

    # Measure isolated peak TFLOPS & f_max strictly from Pillar 2 N=8192, K=8192 isolated trials
    p2_raw = p2["p2bc_raw_trials"]
    iso_tflops = {}
    f_max_vals = []
    for tr in p2_raw:
        if tr["ce_label"] == "CE_0pct" and not tr["cpu72"]:
            for g in tr["per_gpu"]:
                f_max_vals.append(g["sm_clk"])
            if tr["M"] == 4096:
                iso_tflops.setdefault(tr["prec"], []).append(float(np.mean([g["tflops"] for g in tr["per_gpu"]])))
    f_max = float(np.percentile(f_max_vals, 98)) if f_max_vals else 2070.0
    AI_ridge_phys = {}
    for prec in ["BF16", "FP8", "NVFP4"]:
        tf = float(np.median(iso_tflops[prec]))
        # Peak TFLOPS / Peak HBM TB/s = physical ridge arithmetic intensity (FLOPs/byte)
        AI_ridge_phys[prec] = (tf * 1e12) / (B_hbm_peak * 1e9)

    # Extract Pillar 3 Channel 3 constants (delta_2cta, delta_die)
    # Compute 2-CTA vs 1-CTA excess at K=8192, S_comp=72 from p3a_trials
    p3a = p3["p3a_trials"]
    def med_tf(gc_lbl, K_val, kern):
        vals = [float(np.mean([g["tflops"] for g in t["per_gpu"]]))
                for t in p3a if t["gc"] == gc_lbl and t["K"] == K_val and t["kernel"] == kern]
        return float(np.median(vals)) if vals else 1.0
    tf_1_152 = med_tf("S152_cosched8", 8192, "1Sm")
    tf_2_152 = med_tf("S152_cosched8", 8192, "2Sm")
    tf_1_72 = med_tf("S72_cosched8", 8192, "1Sm")
    tf_2_72 = med_tf("S72_cosched8", 8192, "2Sm")
    ratio_1 = tf_1_72 / max(tf_1_152, 1e-6)
    ratio_2 = tf_2_72 / max(tf_2_152, 1e-6)
    delta_2cta = max(0.0, (ratio_1 / max(ratio_2, 1e-6)) - 1.0)
    delta_die = 0.0
    p3b = p3.get("p3b_die_skew_trials", [])
    sk_bw = [float(np.mean(r["bw_gbs_4"])) for r in p3b if r["test"] == "multislice_48sm_gc" and r["variant"] == "DieSkew_6x8" and r["comm_mode"] == "CE_100pct"]
    bl_bw = [float(np.mean(r["bw_gbs_4"])) for r in p3b if r["test"] == "multislice_48sm_gc" and r["variant"] == "DieBal_3+3x8" and r["comm_mode"] == "CE_100pct"]
    if sk_bw and bl_bw:
        delta_die = max(0.0, (float(np.median(bl_bw)) / max(float(np.median(sk_bw)), 1e-6)) - 1.0)

    constants = {
        "B_hbm_peak_gbs": B_hbm_peak,
        "L2_phys_mb": L2_phys,
        "delta_L2_mb": 14.0,
        "f_max_mhz": f_max,
        "P_cap_gpu_w": 1400.0,
        "P_static_w": P_static,
        "p_TX_w_per_tbps": p_TX,
        "p_RX_w_per_tbps": p_RX,
        "AI_ridge_phys": AI_ridge_phys,
        "S_tot": int(p0["probe0_sm_count"]),
        "delta_2cta": float(delta_2cta),
        "delta_die": float(delta_die),
    }

    # Build calibration dataset strictly from Pillar 1A (N=8192, K=8192), Pillar 1B (L2 cliff), and Pillar 2B (N=8192, K=8192)!
    def gemm_bytes(prec, M, N=8192, K=8192):
        if prec == "BF16": return (M*K + K*N + M*N) * 2
        if prec == "FP8": return M*K + K*N + M*N*2
        return int((M*K + K*N) * 0.5625 + M*N*2)

    cal_gemm_pts = []
    # 1. From Pillar 1A directional GEMMs (N=8192, K=8192)
    p1a_sum = p1["p1a_directional_gemm_summary"]
    p1a_raw = p1["p1a_raw_trials"]
    iso_p1a = {}
    for tr in p1a_raw:
        if tr["mode"] == "CE_0pct":
            iso_p1a.setdefault(tr["workload"], []).append(tr)
    for wname, modes in p1a_sum.items():
        if "warm" in wname:
            continue
        prec = wname.split("_")[0]
        M = int(wname.split("_")[1][1:])
        iso_trs = iso_p1a[wname]
        # Per-GEMM isolated time from bw_gbs & D_comp
        D_comp = gemm_bytes(prec, M)
        iso_bw = float(np.median([np.mean([g["bw_gbs"] for g in t["per_gpu"]]) for t in iso_trs]))
        t_iso_ms = (D_comp / (iso_bw * 1e9)) * 1e3
        f_iso = float(np.median([np.mean([g["sm_clk"] for g in t["per_gpu"]]) for t in iso_trs]))
        P_iso = float(np.median([np.mean([g["power_w"] for g in t["per_gpu"]]) for t in iso_trs]))
        for mname in ["CE_TX_only", "CE_RX_only", "CE_Bidir_half", "CE_Bidir_full"]:
            if mname not in modes:
                continue
            md = modes[mname]
            cal_gemm_pts.append({
                "src": f"p1a_{wname}_{mname}", "prec": prec, "M": M, "N": 8192, "K": 8192,
                "D_comp_bytes": D_comp, "W_comp_mb": 512.0, "t_iso_ms": t_iso_ms,
                "f_iso_mhz": f_iso, "P_iso_w": P_iso,
                "B_TX_gbs": md["mean_tx_gbs"], "B_RX_gbs": md["mean_rx_gbs"],
                "obs_cycle_pct": md["median_cycle_pct"], "obs_wall_pct": md["median_wall_pct"],
                "weight": 1.0,
            })

    # 2. From Pillar 2B sustained steady-state GEMMs (N=8192, K=8192, BF16/FP8/NVFP4 x M=256/1024/4096)
    p2_cs = p2["p2bc_condition_summary"]
    p2_iso_raw = {}
    for tr in p2_raw:
        if tr["ce_label"] == "CE_0pct" and not tr["cpu72"]:
            p2_iso_raw.setdefault((tr["prec"], tr["M"]), []).append(tr)
    for cname, cs in p2_cs.items():
        if cname.endswith("_iso") or "CPU72" in cname:
            continue
        parts = cname.split("_")
        prec, M = parts[0], int(parts[1][1:])
        iso_trs = p2_iso_raw[(prec, M)]
        t_iso_ms = float(np.median([np.mean([g["ms_per_gemm"] for g in t["per_gpu"]]) for t in iso_trs]))
        f_iso = float(p2_cs[f"{prec}_M{M}_iso"]["median_sm_clk_mhz"])
        P_iso = float(p2_cs[f"{prec}_M{M}_iso"]["sustained_mean_power_w"])
        B_bidir = float(cs["mean_bidir_gbs"])
        cal_gemm_pts.append({
            "src": f"p2b_{cname}", "prec": prec, "M": M, "N": 8192, "K": 8192,
            "D_comp_bytes": gemm_bytes(prec, M), "W_comp_mb": 512.0, "t_iso_ms": t_iso_ms,
            "f_iso_mhz": f_iso, "P_iso_w": P_iso,
            "B_TX_gbs": 0.5 * B_bidir, "B_RX_gbs": 0.5 * B_bidir,
            "obs_cycle_pct": cs["median_cycle_pct"], "obs_wall_pct": cs["median_wall_pct"],
            "weight": 1.5,
        })

    # 3. Fit Ch2 L2 Capacity-Cliff parameters (c_RX, eta_L2) strictly on Pillar 1B L2 cliff sweep!
    p1b_sum = p1["p1b_l2_cliff_summary"]
    l2_pts = []
    for w_str, modes in p1b_sum.items():
        W = float(w_str)
        for mname in ["CE_RX_only", "CE_Bidir_full"]:
            if mname in modes:
                l2_pts.append((W, modes[mname]["mean_rx_gbs"] / 1000.0, modes[mname]["median_cycle_pct"]))
    def res_l2(x):
        c_rx, eta = x
        errs = []
        for W, brx_t, obs_c in l2_pts:
            L2_eff = L2_phys - c_rx * brx_t
            h0 = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (L2_phys - W) / constants["delta_L2_mb"]))))
            h1 = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (L2_eff - W) / constants["delta_L2_mb"]))))
            pred = 100.0 * eta * max(0.0, h0 - h1)
            errs.append(pred - obs_c)
        return np.array(errs)
    opt_l2 = least_squares(res_l2, [35.0, 0.5], bounds=([0.0, 0.0], [100.0, 3.0]))
    c_RX_fit, eta_L2_fit = float(opt_l2.x[0]), float(opt_l2.x[1])

    # 4. Fit remaining 8 physical parameters (k_TX, k_RX, p_ridge, r_scale, gamma_burst, lambda_stall, alpha_droop, alpha_boost)
    #    jointly on cal_gemm_pts (cycle + wall residuals) with mild physical regularization!
    def unpack_params(x):
        return {
            "k_TX": float(x[0]),
            "k_RX": float(x[1]),
            "p_ridge": float(x[2]),
            "r_scale": float(x[3]),
            "gamma_burst": float(x[4]),
            "c_RX": c_RX_fit,
            "eta_L2": eta_L2_fit,
            "lambda_stall": float(x[5]),
            "alpha_droop": float(x[6]),
            "alpha_boost": float(x[7]),
        }

    def res_gemm(x):
        pr = unpack_params(x)
        errs = []
        for pt in cal_gemm_pts:
            pred = predict_c4(pt, pr, constants)
            w = pt["weight"]
            errs.append(w * (pred["s_cycle_pct"] - pt["obs_cycle_pct"]))
            errs.append(w * 1.2 * (pred["s_wall_pct"] - pt["obs_wall_pct"]))
        # Mild L2 regularization toward physical priors
        errs.append(0.3 * (pr["p_ridge"] - 2.0))
        errs.append(0.3 * (pr["r_scale"] - 1.0))
        errs.append(0.2 * (pr["alpha_droop"] - 1.5))
        errs.append(0.2 * (pr["alpha_boost"] - 2.0))
        return np.array(errs)

    x0 = [0.25, 1.5, 2.0, 1.0, 0.5, 1.0, float(p2["p2_clock_law_fit"]["alpha"]), 2.5]
    lb = [0.0,  0.0, 0.5, 0.15, 0.0, 0.0, 0.5, 0.5]
    ub = [3.0,  6.0, 6.0, 5.0,  5.0, 5.0, 5.0, 12.0]
    opt = least_squares(res_gemm, x0, bounds=(lb, ub), max_nfev=4000)
    fitted_params = unpack_params(opt.x)

    # Evaluate in-sample calibration fit quality (strictly on N=8192, K=8192!)
    in_sample_errs_wall, in_sample_errs_cyc = [], []
    for pt in cal_gemm_pts:
        pred = predict_c4(pt, fitted_params, constants)
        in_sample_errs_wall.append(100.0 * abs((1 + pt["obs_wall_pct"]/100.0) - (1 + pred["s_wall_pct"]/100.0)) / (1 + pt["obs_wall_pct"]/100.0))
        in_sample_errs_cyc.append(100.0 * abs((1 + pt["obs_cycle_pct"]/100.0) - (1 + pred["s_cycle_pct"]/100.0)) / (1 + pt["obs_cycle_pct"]/100.0))

    # Compute canonical SHA-256 checksum of frozen parameters + constants
    canonical_payload = json.dumps({"params": fitted_params, "constants": constants}, sort_keys=True, separators=(",", ":"))
    sha256_hash = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

    model_doc = {
        "model_name": "C4-Roofline",
        "schema_version": 1,
        "frozen_timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "cal_only_verified": True,
        "calibration_shape": "N=8192, K=8192 + Pillar 1B/3 microbenchmarks ONLY (ZERO held-out LLM shapes)",
        "calibration_input_files": CALIBRATION_FILES,
        "n_calibration_gemm_points": len(cal_gemm_pts),
        "n_fitted_parameters": len(fitted_params),
        "params_sha256": sha256_hash,
        "params": fitted_params,
        "constants": constants,
        "in_sample_calibration_fit": {
            "wall_runtime_mape_pct": float(np.mean(in_sample_errs_wall)),
            "cycle_runtime_mape_pct": float(np.mean(in_sample_errs_cyc)),
        },
    }
    out_path = os.path.join(OUT_DIR, "p4_c4_roofline_model.json")
    with open(out_path, "w") as f:
        json.dump(model_doc, f, indent=2)

    print("=== Stage 4.1 FROZEN C4-Roofline Model ===", flush=True)
    print(f"  params_sha256 = {sha256_hash}", flush=True)
    print(f"  n_fitted_params = {len(fitted_params)} | n_cal_points = {len(cal_gemm_pts)}", flush=True)
    print(f"  In-sample calibration MAPE: wall={model_doc['in_sample_calibration_fit']['wall_runtime_mape_pct']:.2f}%, cycle={model_doc['in_sample_calibration_fit']['cycle_runtime_mape_pct']:.2f}%", flush=True)
    print("  Params:", json.dumps(fitted_params, indent=2), flush=True)


if __name__ == "__main__":
    main()
