#!/usr/bin/env python3
"""
Round 03 — Experiment R3-B Part 2 (AC2 / R-M02):
STRICT ZERO-LEAKAGE C4-Roofline v2 Parameter Calibration & Cryptographic SHA-256 Freeze.

Reads ONLY strictly non-LLM calibration artifacts:
  1. Round 02 Pillars 0-3 (N=8192, K=8192 GEMMs + microbenchmarks):
     - p0_preflight_probe.json
     - p1_directional_ce_and_l2_cliff.json
     - p1_synthetic_engines_and_fullmesh.json
     - p2_dvfs_power_and_module2900w.json
     - p3_green_ctx_disentanglement.json
  2. Round 03 synthetic non-LLM per-die L2 sweep (K=8192, N in {4096..24576}):
     - r3b_nvfp4_perdie_l2_sweep.json

NEVER accesses p4_heldout_llm_validation.json or ANY of the 5 held-out production
LLM projection shapes!

Two physically grounded upgrades over C4-Roofline v1:
  - Upgrade A (Saturating L_q HBM+Directional Blend):
      s_ch1 = (s_hbm_roof^q + s_dir^q)^(1/q), eliminating linear double-counting
      when B_comp_iso approaches B_hbm_peak (wide-matrix M=64).
  - Upgrade B (1-CTA NVFP4 Per-Die L2 Weight-Reload Term):
      On 1-CTA NVFP4 kernels, weights exceeding GB300's per-die L2 capacity
      (L2_die = L2_phys/2 = 64.625 MiB, shrunk by RX write allocation
      L2_die_eff = L2_die - (c_RX/2)*(B_RX/1000)) trigger intra-GEMM HBM weight
      reloads that expose high-M GEMMs to directional CE turnaround.

Also explicitly documents p_TX / p_RX bidirectional normalization (R-REP02).
Freezes all parameters + constants with canonical SHA-256 into:
  artifacts/r3b_c4_roofline_v2_model.json
"""
import os
import sys
import json
import math
import hashlib
import datetime
import numpy as np
from scipy.optimize import least_squares

CAL_R2_DIR = sys.argv[1] if len(sys.argv) > 1 else "/work/cal_r2"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "/work/artifacts"

R2_CALIBRATION_FILES = [
    "p0_preflight_probe.json",
    "p1_directional_ce_and_l2_cliff.json",
    "p1_synthetic_engines_and_fullmesh.json",
    "p2_dvfs_power_and_module2900w.json",
    "p3_green_ctx_disentanglement.json",
]

FORBIDDEN_HELDOUT_SHAPES = {
    (8192, 28672), (28672, 8192),
    (7168, 18432), (18432, 7168),
    (8192, 29568), (29568, 8192),
}


def compute_w_mat_mib(prec, N, K):
    if prec == "BF16":
        b = float(N) * float(K) * 2.0
    elif prec == "FP8":
        b = float(N) * float(K) * 1.0
    else:
        # NVFP4: 0.5 B data + 1/16 B E4M3 scale factor = 0.5625 B/elem
        b = float(N) * float(K) * 0.5625
    return b / (1024.0 * 1024.0)


def predict_c4_v2(obs, params, constants, ablations=None):
    """
    Closed-form Four-Channel Coupled Overlap Model (C4-Roofline v2).
    Strictly takes M0_isolated observables + target comm rates + matrix dimensions.
    Supported ablations (recomputing BOTH s_cycle_pct and s_wall_pct independently!):
      - no_Ch1_dir:         disable directional RX/TX turnaround term (leaves only s_hbm_roof)
      - no_Ch2_L2:          disable unified L2 capacity-cliff eviction term
      - no_Ch3_GC:          disable Green Context SM/2-CTA/die-skew scaling
      - no_Ch4_DVFS:        disable bidirectional TDP/DVFS clock law (f_ratio = 1.0)
      - no_SaturatingBlend: revert Upgrade A to v1 additive blend (q = 1.0)
      - no_PerDieL2_Reload: disable Upgrade B (1-CTA NVFP4 per-die L2 weight-reload term)
    """
    abl = ablations or {}
    B_hbm_peak = constants["B_hbm_peak_gbs"]
    L2_phys = constants["L2_phys_mib"]
    L2_die = constants["L2_per_die_mib"]
    delta_L2 = constants["delta_L2_mib"]
    delta_L2_die = constants["delta_L2_die_mib"]
    f_max = constants["f_max_mhz"]
    P_cap_gpu = constants["P_cap_gpu_w"]
    P_static = constants["P_static_w"]
    p_TX = constants["p_TX_w_per_tbps"]
    p_RX = constants["p_RX_w_per_tbps"]
    prec = obs["prec"]
    ai_ridge_base = constants["AI_ridge_phys"][prec]

    B_TX = float(obs["B_TX_gbs"])
    B_RX = float(obs["B_RX_gbs"])
    B_nvl = B_TX + B_RX
    D_comp = float(obs["D_comp_bytes"])
    t_iso_s = float(obs["t_iso_ms"]) * 1e-3
    B_comp_iso = (D_comp / max(t_iso_s, 1e-9)) / 1e9  # decimal GB/s
    flops = 2.0 * float(obs["M"]) * float(obs["N"]) * float(obs["K"])
    AI = flops / max(D_comp, 1.0)

    W_mat_mib = float(obs.get("W_mat_mib", compute_w_mat_mib(prec, obs["N"], obs["K"])))

    # Channel 1: HBM3e + Directional R/W Turnaround (Upgrade A: Saturating L_q Blend + Upgrade B: 1-CTA Per-Die L2 Reload)
    s_hbm_roof = max(0.0, B_comp_iso / max(1e-6, B_hbm_peak - B_nvl) - 1.0)
    if abl.get("no_Ch1_dir", False):
        s_ch1 = s_hbm_roof
        phi_reload = 0.0
    else:
        ai_eff = max(1.0, ai_ridge_base * params["r_scale"])
        phi_ai = 1.0 / (1.0 + (AI / ai_eff) ** params["p_ridge"])

        # Upgrade B: 1-CTA NVFP4 per-die L2 (64.625 MiB) intra-GEMM weight-reload exposure
        if (prec == "NVFP4") and (not abl.get("no_PerDieL2_Reload", False)):
            L2_die_eff = L2_die - 0.5 * params["c_RX"] * (B_RX / 1000.0)
            z_die = max(-40.0, min(40.0, (W_mat_mib - L2_die_eff) / delta_L2_die))
            sig_die = 1.0 / (1.0 + math.exp(-z_die))
            phi_reload = params["rho_base_1cta"] + params["rho_die_1cta"] * sig_die
            phi_mem_eff = phi_ai + (1.0 - phi_ai) * phi_reload
        else:
            phi_reload = 0.0
            phi_mem_eff = phi_ai

        dir_raw = params["k_TX"] * (B_TX / B_hbm_peak) + params["k_RX"] * (B_RX / B_hbm_peak)
        s_dir = phi_mem_eff * dir_raw

        # Upgrade A: Saturating L_q smooth-max blend (q=1 reverts to v1 additive double-counting)
        q = 1.0 if abl.get("no_SaturatingBlend", False) else params["q_blend"]
        if s_hbm_roof <= 0.0:
            s_ch1 = s_dir
        elif s_dir <= 0.0:
            s_ch1 = s_hbm_roof
        else:
            s_ch1 = (s_hbm_roof ** q + s_dir ** q) ** (1.0 / q)

    # Channel 2: Unified L2 Capacity-Cliff Eviction (129.25 MiB)
    if abl.get("no_Ch2_L2", False):
        s_ch2 = 0.0
    else:
        W_ws = float(obs.get("W_comp_mb", 512.0))
        L2_eff = L2_phys - params["c_RX"] * (B_RX / 1000.0)
        h_iso = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (L2_phys - W_ws) / delta_L2))))
        h_ovl = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (L2_eff - W_ws) / delta_L2))))
        s_ch2 = params["eta_L2"] * max(0.0, h_iso - h_ovl)

    # Channel 3: Green Context SM / 2-CTA / Die-Skew Scaling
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
        "phi_reload": float(phi_reload),
        "s_cycle_pct": 100.0 * s_cycle,
        "f_ratio": float(f_ratio),
        "s_wall_pct": 100.0 * s_wall,
    }


def main():
    for fn in R2_CALIBRATION_FILES:
        fp = os.path.join(CAL_R2_DIR, fn)
        assert os.path.exists(fp), f"Missing R2 calibration input: {fp}"
    r3b_sweep_path = os.path.join(OUT_DIR, "r3b_nvfp4_perdie_l2_sweep.json")
    assert os.path.exists(r3b_sweep_path), f"Missing R3-B synthetic sweep input: {r3b_sweep_path}"

    with open(os.path.join(CAL_R2_DIR, "p0_preflight_probe.json")) as f:
        p0 = json.load(f)
    with open(os.path.join(CAL_R2_DIR, "p1_directional_ce_and_l2_cliff.json")) as f:
        p1 = json.load(f)
    with open(os.path.join(CAL_R2_DIR, "p2_dvfs_power_and_module2900w.json")) as f:
        p2 = json.load(f)
    with open(os.path.join(CAL_R2_DIR, "p3_green_ctx_disentanglement.json")) as f:
        p3 = json.load(f)
    with open(r3b_sweep_path) as f:
        r3b = json.load(f)

    assert r3b.get("zero_overlap_with_heldout_llm_verified") is True

    B_hbm_peak = float(p0["probe0_hbm_peak_rw50_gbs"])
    L2_phys = float(p0["probe0_l2_cache_mb"])  # 129.25 MiB (135,528,448 B / 2^20)
    P_static = float(p2["p2a_ce_only_summary"]["CE_0pct"]["median_power_w"])
    tax_tot = float(p2["p2_nv18_power_tax_w_per_tbps"])

    # Document p_TX / p_RX bidirectional normalization explicitly (resolves R-REP02)
    tx_unidir = max(1.0, float(p2.get("p2a_idle_tx_w_per_tbps", tax_tot)))
    rx_unidir = max(1.0, float(p2.get("p2a_idle_rx_w_per_tbps", tax_tot)))
    norm_factor = (2.0 * tax_tot) / (tx_unidir + rx_unidir)
    p_TX = tx_unidir * norm_factor
    p_RX = rx_unidir * norm_factor

    # Isolated peak TFLOPS & f_max strictly from Pillar 2 N=8192, K=8192 isolated trials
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
    AI_ridge_phys = {
        prec: (float(np.median(iso_tflops[prec])) * 1e12) / (B_hbm_peak * 1e9)
        for prec in ["BF16", "FP8", "NVFP4"]
    }

    # Pillar 3 Channel 3 constants
    p3a = p3["p3a_trials"]
    def med_tf(gc_lbl, K_val, kern):
        vals = [float(np.mean([g["tflops"] for g in t["per_gpu"]]))
                for t in p3a if t["gc"] == gc_lbl and t["K"] == K_val and t["kernel"] == kern]
        return float(np.median(vals)) if vals else 1.0
    ratio_1 = med_tf("S72_cosched8", 8192, "1Sm") / max(med_tf("S152_cosched8", 8192, "1Sm"), 1e-6)
    ratio_2 = med_tf("S72_cosched8", 8192, "2Sm") / max(med_tf("S152_cosched8", 8192, "2Sm"), 1e-6)
    delta_2cta = max(0.0, (ratio_1 / max(ratio_2, 1e-6)) - 1.0)
    delta_die = 0.0
    p3b = p3.get("p3b_die_skew_trials", [])
    sk_bw = [float(np.mean(r["bw_gbs_4"])) for r in p3b if r["test"] == "multislice_48sm_gc" and r["variant"] == "DieSkew_6x8" and r["comm_mode"] == "CE_100pct"]
    bl_bw = [float(np.mean(r["bw_gbs_4"])) for r in p3b if r["test"] == "multislice_48sm_gc" and r["variant"] == "DieBal_3+3x8" and r["comm_mode"] == "CE_100pct"]
    if sk_bw and bl_bw:
        delta_die = max(0.0, (float(np.median(bl_bw)) / max(float(np.median(sk_bw)), 1e-6)) - 1.0)

    constants = {
        "B_hbm_peak_gbs": B_hbm_peak,
        "L2_phys_mib": L2_phys,
        "L2_per_die_mib": L2_phys / 2.0,
        "delta_L2_mib": 14.0,
        "delta_L2_die_mib": 7.0,
        "f_max_mhz": f_max,
        "P_cap_gpu_w": 1400.0,
        "P_static_w": P_static,
        "p_TX_idle_unidir_w_per_tbps": tx_unidir,
        "p_RX_idle_unidir_w_per_tbps": rx_unidir,
        "p_bidir_slope_w_per_tbps": tax_tot,
        "p_txrx_bidir_norm_factor": norm_factor,
        "p_TX_w_per_tbps": p_TX,
        "p_RX_w_per_tbps": p_RX,
        "AI_ridge_phys": AI_ridge_phys,
        "S_tot": int(p0["probe0_sm_count"]),
        "delta_2cta": float(delta_2cta),
        "delta_die": float(delta_die),
    }

    # Build strictly non-LLM calibration dataset:
    # (1) Pillar 1A (8192x8192), (2) Pillar 2B (8192x8192), (3) R3-B synthetic K=8192, N=4096..24576
    def gemm_bytes(prec, M, N=8192, K=8192):
        if prec == "BF16": return (M*K + K*N + M*N) * 2
        if prec == "FP8": return M*K + K*N + M*N*2
        return int((M*K + K*N) * 0.5625 + M*N*2)

    cal_pts = []

    # 1. Pillar 1A directional GEMMs (8192x8192)
    p1a_sum = p1["p1a_directional_gemm_summary"]
    iso_p1a = {}
    for tr in p1["p1a_raw_trials"]:
        if tr["mode"] == "CE_0pct":
            iso_p1a.setdefault(tr["workload"], []).append(tr)
    for wname, modes in p1a_sum.items():
        if "warm" in wname:
            continue
        prec = wname.split("_")[0]
        M = int(wname.split("_")[1][1:])
        D_comp = gemm_bytes(prec, M)
        iso_trs = iso_p1a[wname]
        iso_bw = float(np.median([np.mean([g["bw_gbs"] for g in t["per_gpu"]]) for t in iso_trs]))
        t_iso_ms = (D_comp / (iso_bw * 1e9)) * 1e3
        f_iso = float(np.median([np.mean([g["sm_clk"] for g in t["per_gpu"]]) for t in iso_trs]))
        P_iso = float(np.median([np.mean([g["power_w"] for g in t["per_gpu"]]) for t in iso_trs]))
        for mname in ["CE_TX_only", "CE_RX_only", "CE_Bidir_half", "CE_Bidir_full"]:
            if mname not in modes:
                continue
            md = modes[mname]
            cal_pts.append({
                "src": f"p1a_{wname}_{mname}", "prec": prec, "M": M, "N": 8192, "K": 8192,
                "D_comp_bytes": D_comp, "W_comp_mb": 512.0, "W_mat_mib": compute_w_mat_mib(prec, 8192, 8192),
                "t_iso_ms": t_iso_ms, "f_iso_mhz": f_iso, "P_iso_w": P_iso,
                "B_TX_gbs": md["mean_tx_gbs"], "B_RX_gbs": md["mean_rx_gbs"],
                "obs_cycle_pct": md["median_cycle_pct"], "obs_wall_pct": md["median_wall_pct"],
                "weight": 1.0,
            })

    # 2. Pillar 2B sustained steady-state GEMMs (8192x8192)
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
        cal_pts.append({
            "src": f"p2b_{cname}", "prec": prec, "M": M, "N": 8192, "K": 8192,
            "D_comp_bytes": gemm_bytes(prec, M), "W_comp_mb": 512.0, "W_mat_mib": compute_w_mat_mib(prec, 8192, 8192),
            "t_iso_ms": t_iso_ms, "f_iso_mhz": f_iso, "P_iso_w": P_iso,
            "B_TX_gbs": 0.5 * B_bidir, "B_RX_gbs": 0.5 * B_bidir,
            "obs_cycle_pct": cs["median_cycle_pct"], "obs_wall_pct": cs["median_wall_pct"],
            "weight": 1.5,
        })

    # 3. Round 03 Synthetic Non-LLM Per-Die L2 Sweep & Wide-Matrix Controls (K=8192, N in {4096..24576})
    for row in r3b["sweep_summary"]:
        N_s, K_s = int(row["N"]), int(row["K"])
        assert (N_s, K_s) not in FORBIDDEN_HELDOUT_SHAPES, f"LEAKAGE DETECTED: ({N_s}, {K_s})"
        assert (K_s, N_s) not in FORBIDDEN_HELDOUT_SHAPES, f"LEAKAGE DETECTED: ({K_s}, {N_s})"
        for mname in ["CE_TX_only", "CE_RX_only", "CE_Bidir_full"]:
            md = row["modes"][mname]
            # Higher weight on wide-matrix M=64 saturation control & bidirectional sweep points
            w = 1.8 if (row["M"] == 64 and mname == "CE_Bidir_full") else (1.0 if mname == "CE_Bidir_full" else 0.6)
            cal_pts.append({
                "src": f"r3b_{row['prec']}_N{N_s}_M{row['M']}_{mname}",
                "prec": row["prec"], "M": int(row["M"]), "N": N_s, "K": K_s,
                "D_comp_bytes": int(row["D_comp_bytes"]), "W_comp_mb": 512.0,
                "W_mat_mib": float(row["w_mat_mib"]),
                "t_iso_ms": float(row["t_iso_ms_med"]),
                "f_iso_mhz": float(row["f_iso_mhz_med"]),
                "P_iso_w": float(row["P_iso_w_med"]),
                "B_TX_gbs": float(md["mean_tx_gbs"]),
                "B_RX_gbs": float(md["mean_rx_gbs"]),
                "obs_cycle_pct": float(md["median_cycle_pct"]),
                "obs_wall_pct": float(md["median_wall_pct"]),
                "weight": w,
            })

    # Fit Ch2 Unified L2 Capacity-Cliff parameters (c_RX, eta_L2) strictly on Pillar 1B L2 cliff sweep!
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
            h0 = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (L2_phys - W) / constants["delta_L2_mib"]))))
            h1 = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (L2_eff - W) / constants["delta_L2_mib"]))))
            errs.append(100.0 * eta * max(0.0, h0 - h1) - obs_c)
        return np.array(errs)
    opt_l2 = least_squares(res_l2, [35.0, 0.5], bounds=([0.0, 0.0], [100.0, 3.0]))
    c_RX_fit, eta_L2_fit = float(opt_l2.x[0]), float(opt_l2.x[1])

    # Fit remaining 10 physical parameters jointly on strictly non-LLM cal_pts (12 total parameters)
    def unpack_params(x):
        return {
            "k_TX": float(x[0]),
            "k_RX": float(x[1]),
            "p_ridge": float(x[2]),
            "r_scale": float(x[3]),
            "q_blend": float(x[4]),
            "rho_base_1cta": float(x[5]),
            "rho_die_1cta": float(x[6]),
            "c_RX": c_RX_fit,
            "eta_L2": eta_L2_fit,
            "lambda_stall": float(x[7]),
            "alpha_droop": float(x[8]),
            "alpha_boost": float(x[9]),
        }

    def res_gemm(x):
        pr = unpack_params(x)
        errs = []
        for pt in cal_pts:
            pred = predict_c4_v2(pt, pr, constants)
            w = pt["weight"]
            errs.append(w * (pred["s_cycle_pct"] - pt["obs_cycle_pct"]))
            errs.append(w * 1.2 * (pred["s_wall_pct"] - pt["obs_wall_pct"]))
        # Mild physical regularization
        errs.append(0.3 * (pr["p_ridge"] - 2.0))
        errs.append(0.3 * (pr["r_scale"] - 1.5))
        errs.append(0.2 * (pr["q_blend"] - 3.0))
        errs.append(0.2 * (pr["alpha_droop"] - 1.5))
        errs.append(0.2 * (pr["alpha_boost"] - 2.0))
        return np.array(errs)

    x0 = [0.40, 1.40, 2.2, 2.2, 3.5, 0.20, 0.90, 0.8, float(p2["p2_clock_law_fit"]["alpha"]), 2.0]
    lb = [0.0,  0.0,  0.5, 0.2, 1.0, 0.0,  0.0,  0.0, 0.5, 0.5]
    ub = [3.0,  6.0,  6.0, 6.0, 12.0, 1.2, 3.0,  5.0, 5.0, 12.0]
    opt = least_squares(res_gemm, x0, bounds=(lb, ub), max_nfev=6000)
    fitted_params = unpack_params(opt.x)

    # In-sample calibration fit quality (strictly non-LLM shapes!)
    in_w, in_c = [], []
    ow_l, pw_l = [], []
    for pt in cal_pts:
        pred = predict_c4_v2(pt, fitted_params, constants)
        in_w.append(100.0 * abs((1 + pt["obs_wall_pct"]/100.0) - (1 + pred["s_wall_pct"]/100.0)) / (1 + pt["obs_wall_pct"]/100.0))
        in_c.append(100.0 * abs((1 + pt["obs_cycle_pct"]/100.0) - (1 + pred["s_cycle_pct"]/100.0)) / (1 + pt["obs_cycle_pct"]/100.0))
        ow_l.append(pt["obs_wall_pct"]); pw_l.append(pred["s_wall_pct"])
    ow_a, pw_a = np.array(ow_l), np.array(pw_l)
    in_r2 = float(1.0 - np.sum((ow_a - pw_a)**2) / max(np.sum((ow_a - np.mean(ow_a))**2), 1e-12))

    canonical_payload = json.dumps({"params": fitted_params, "constants": constants}, sort_keys=True, separators=(",", ":"))
    sha256_hash = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

    model_doc = {
        "model_name": "C4-Roofline-v2",
        "schema_version": 2,
        "frozen_timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "cal_only_verified": True,
        "zero_heldout_llm_leakage_verified": True,
        "calibration_shapes": "N=8192,K=8192 + Pillar 1B/3 microbenchmarks + R3-B synthetic K=8192,N=4096..24576 ONLY (ZERO held-out LLM shapes)",
        "calibration_input_files": R2_CALIBRATION_FILES + ["r3b_nvfp4_perdie_l2_sweep.json"],
        "n_calibration_gemm_points": len(cal_pts),
        "n_fitted_parameters": len(fitted_params),
        "params_sha256": sha256_hash,
        "params": fitted_params,
        "constants": constants,
        "in_sample_calibration_fit": {
            "wall_runtime_mape_pct": float(np.mean(in_w)),
            "cycle_runtime_mape_pct": float(np.mean(in_c)),
            "wall_slowdown_r2": in_r2,
        },
    }
    out_path = os.path.join(OUT_DIR, "r3b_c4_roofline_v2_model.json")
    with open(out_path, "w") as f:
        json.dump(model_doc, f, indent=2)

    print("=== R3-B FROZEN C4-Roofline v2 Model (STRICT ZERO LEAKAGE) ===", flush=True)
    print(f"  params_sha256    = {sha256_hash}", flush=True)
    print(f"  n_fitted_params  = {len(fitted_params)} | n_cal_points = {len(cal_pts)}", flush=True)
    print(f"  p_TX/p_RX norm   = {norm_factor:.4f}x (unidir {tx_unidir:.2f}/{rx_unidir:.2f} -> bidir-norm {p_TX:.2f}/{p_RX:.2f} W/TBps)", flush=True)
    print(f"  In-sample cal    : wall MAPE={np.mean(in_w):.2f}%, cycle MAPE={np.mean(in_c):.2f}%, wall R^2={in_r2:.4f}", flush=True)
    print("  Frozen Params    :", json.dumps(fitted_params, indent=2), flush=True)


if __name__ == "__main__":
    main()
