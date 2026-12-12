#!/usr/bin/env python3
"""
Round 03 — Experiment R3-B Part 3 (AC2 / R-M02 & R-REP01):
Strict Out-of-Sample Evaluation of SHA-256 Frozen C4-Roofline v2 on the EXACT 60
Held-Out Production LLM Projection Points from Round 02 + FIXED Table 5 Ablations!

Fixes bug R-REP01:
  Independently recomputes BOTH wall AND cycle runtime MAPE, slowdown MAE (pp),
  slowdown R^2, absolute runtime R^2, Pearson r, and Spearman rho for EVERY model
  and EVERY ablation (no_Ch1_dir, no_Ch2_L2, no_Ch4_DVFS, no_SaturatingBlend,
  no_PerDieL2_Reload), with an automated assertion confirming no_Ch1_dir changes
  cycle_runtime_mape_pct properly!

Output:
  artifacts/r3b_heldout_v2_validation.json
"""
import os
import sys
import json
import hashlib
import numpy as np
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_c4_roofline_v2 import predict_c4_v2, compute_w_mat_mib

CAL_R2_DIR = sys.argv[1] if len(sys.argv) > 1 else "/work/cal_r2"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "/work/artifacts"


def predict_c4_v1_exact(obs, params, constants, ablations=None):
    """Exact copy of Round 02 C4-Roofline v1 predictor for clean side-by-side comparison."""
    import math
    abl = ablations or {}
    B_hbm_peak = constants["B_hbm_peak_gbs"]
    L2_phys = constants["L2_phys_mb"]
    f_max = constants["f_max_mhz"]
    P_cap_gpu = constants["P_cap_gpu_w"]
    P_static = constants["P_static_w"]
    p_TX = constants["p_TX_w_per_tbps"]
    p_RX = constants["p_RX_w_per_tbps"]
    ai_ridge_base = constants["AI_ridge_phys"][obs["prec"]]

    B_TX, B_RX = float(obs["B_TX_gbs"]), float(obs["B_RX_gbs"])
    B_nvl = B_TX + B_RX
    D_comp = float(obs["D_comp_bytes"])
    t_iso_s = float(obs["t_iso_ms"]) * 1e-3
    B_comp_iso = (D_comp / max(t_iso_s, 1e-9)) / 1e9
    AI = (2.0 * float(obs["M"]) * float(obs["N"]) * float(obs["K"])) / max(D_comp, 1.0)

    s_hbm_roof = max(0.0, B_comp_iso / max(1e-6, B_hbm_peak - B_nvl) - 1.0)
    if abl.get("no_Ch1_dir", False):
        s_ch1 = s_hbm_roof
    else:
        ai_eff = max(1.0, ai_ridge_base * params["r_scale"])
        phi_mem = 1.0 / (1.0 + (AI / ai_eff) ** params["p_ridge"])
        util_hbm = min(1.5, B_comp_iso / max(B_hbm_peak, 1.0))
        dir_term = params["k_TX"] * (B_TX / B_hbm_peak) + params["k_RX"] * (B_RX / B_hbm_peak)
        s_ch1 = s_hbm_roof + phi_mem * dir_term * (1.0 + params["gamma_burst"] * util_hbm)

    if abl.get("no_Ch2_L2", False):
        s_ch2 = 0.0
    else:
        W = float(obs.get("W_comp_mb", 512.0))
        L2_eff = L2_phys - params["c_RX"] * (B_RX / 1000.0)
        delta_L2 = constants["delta_L2_mb"]
        h_iso = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (L2_phys - W) / delta_L2))))
        h_ovl = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (L2_eff - W) / delta_L2))))
        s_ch2 = params["eta_L2"] * max(0.0, h_iso - h_ovl)

    s_cycle = (1.0 + s_ch1) * (1.0 + s_ch2) - 1.0
    if abl.get("no_Ch4_DVFS", False):
        f_ratio = 1.0
    else:
        P_iso, f_iso = float(obs["P_iso_w"]), float(obs["f_iso_mhz"])
        dP_nv18 = p_TX * (B_TX / 1000.0) + p_RX * (B_RX / 1000.0)
        P_comp_eff = P_static + max(0.0, P_iso - P_static) / (1.0 + params["lambda_stall"] * max(0.0, s_cycle))
        P_req = P_comp_eff + dP_nv18
        if P_req > P_cap_gpu:
            f_ratio = (P_cap_gpu / P_req) ** (1.0 / params["alpha_droop"])
        elif (f_iso < f_max - 15.0) and (P_req < P_iso):
            f_ratio = min(f_max / max(f_iso, 1.0), (P_iso / max(P_req, 1.0)) ** (1.0 / params["alpha_boost"]))
        else:
            f_ratio = 1.0
    s_wall = (1.0 + s_cycle) / max(f_ratio, 0.2) - 1.0
    return {"s_cycle_pct": 100.0 * s_cycle, "s_wall_pct": 100.0 * s_wall}


def compute_full_metrics(obs_wall, pred_wall, obs_cyc, pred_cyc, t_iso_ms=None):
    ow = np.array(obs_wall, dtype=np.float64)
    pw = np.array(pred_wall, dtype=np.float64)
    oc = np.array(obs_cyc, dtype=np.float64)
    pc = np.array(pred_cyc, dtype=np.float64)

    tw_obs = 1.0 + ow / 100.0
    tw_pred = 1.0 + pw / 100.0
    wall_mape = float(100.0 * np.mean(np.abs(tw_obs - tw_pred) / tw_obs))
    wall_mae_pp = float(np.mean(np.abs(ow - pw)))
    r2_wall = float(1.0 - np.sum((ow - pw) ** 2) / max(np.sum((ow - np.mean(ow)) ** 2), 1e-12))

    tc_obs = 1.0 + oc / 100.0
    tc_pred = 1.0 + pc / 100.0
    cyc_mape = float(100.0 * np.mean(np.abs(tc_obs - tc_pred) / tc_obs))
    cyc_mae_pp = float(np.mean(np.abs(oc - pc)))
    r2_cyc = float(1.0 - np.sum((oc - pc) ** 2) / max(np.sum((oc - np.mean(oc)) ** 2), 1e-12))

    # Correlations (guard against constant predictor like Const-4%)
    if np.std(pw) < 1e-12:
        pr_w, sr_w = 0.0, 0.0
    else:
        pr_w = float(pearsonr(ow, pw)[0])
        sr_w = float(spearmanr(ow, pw)[0])
    if np.std(pc) < 1e-12:
        pr_c, sr_c = 0.0, 0.0
    else:
        pr_c = float(pearsonr(oc, pc)[0])
        sr_c = float(spearmanr(oc, pc)[0])

    out = {
        "wall_runtime_mape_pct": wall_mape,
        "wall_slowdown_mae_pp": wall_mae_pp,
        "wall_slowdown_r2": r2_wall,
        "wall_pearson_r": pr_w,
        "wall_spearman_rho": sr_w,
        "cycle_runtime_mape_pct": cyc_mape,
        "cycle_slowdown_mae_pp": cyc_mae_pp,
        "cycle_slowdown_r2": r2_cyc,
        "cycle_pearson_r": pr_c,
        "cycle_spearman_rho": sr_c,
    }
    if t_iso_ms is not None:
        ti = np.array(t_iso_ms, dtype=np.float64)
        abs_obs = ti * tw_obs
        abs_pred = ti * tw_pred
        out["abs_runtime_r2"] = float(1.0 - np.sum((abs_obs - abs_pred) ** 2) / max(np.sum((abs_obs - np.mean(abs_obs)) ** 2), 1e-12))
    return out


def main():
    # 1. Load & cryptographically verify FROZEN C4-Roofline v2 model
    v2_path = os.path.join(OUT_DIR, "r3b_c4_roofline_v2_model.json")
    v1_path = os.path.join(CAL_R2_DIR, "p4_c4_roofline_model.json")
    heldout_path = os.path.join(CAL_R2_DIR, "p4_heldout_llm_validation.json")

    with open(v2_path) as f:
        v2_doc = json.load(f)
    with open(v1_path) as f:
        v1_doc = json.load(f)
    with open(heldout_path) as f:
        ho_doc = json.load(f)

    assert v2_doc["cal_only_verified"] is True
    assert v2_doc["zero_heldout_llm_leakage_verified"] is True
    canon_v2 = json.dumps({"params": v2_doc["params"], "constants": v2_doc["constants"]}, sort_keys=True, separators=(",", ":"))
    chk_v2 = hashlib.sha256(canon_v2.encode("utf-8")).hexdigest()
    assert chk_v2 == v2_doc["params_sha256"], f"v2 SHA-256 mismatch: {chk_v2} != {v2_doc['params_sha256']}"
    print(f"[R3-B Eval] Verified frozen C4-Roofline v2 SHA-256={chk_v2}", flush=True)

    p2, c2 = v2_doc["params"], v2_doc["constants"]
    p1, c1 = v1_doc["params"], v1_doc["constants"]
    B_hbm_peak = c2["B_hbm_peak_gbs"]

    pts = ho_doc["points_60"]
    assert len(pts) == 60

    ablation_names = [
        "no_Ch1_dir",
        "no_Ch2_L2",
        "no_Ch4_DVFS",
        "no_SaturatingBlend",
        "no_PerDieL2_Reload",
    ]
    v1_ablation_names = ["no_Ch1_dir", "no_Ch2_L2", "no_Ch4_DVFS"]

    ow_60, oc_60, tiso_60 = [], [], []
    v2_w_60, v2_c_60 = [], []
    v1_w_60, v1_c_60 = [], []
    ah1_60, const4_60 = [], []
    ab_v2_w = {ab: [] for ab in ablation_names}
    ab_v2_c = {ab: [] for ab in ablation_names}
    ab_v1_w = {ab: [] for ab in v1_ablation_names}
    ab_v1_c = {ab: [] for ab in v1_ablation_names}

    points_eval = []
    # Also evaluate per-seed (seeds 0..4) using per_seed_obs_wall_pct
    per_seed_obs_w = {s: [] for s in range(5)}
    per_seed_v2_w = {s: [] for s in range(5)}
    per_seed_ah1_w = {s: [] for s in range(5)}

    for pt in pts:
        N, K, M, prec = int(pt["N"]), int(pt["K"]), int(pt["M"]), pt["prec"]
        w_mat_mib = compute_w_mat_mib(prec, N, K)
        obs_in = {
            "prec": prec, "M": M, "N": N, "K": K,
            "D_comp_bytes": int(pt["D_comp_bytes"]),
            "W_comp_mb": 512.0,
            "W_mat_mib": w_mat_mib,
            "t_iso_ms": float(pt["t_iso_ms_med"]),
            "f_iso_mhz": float(pt["f_iso_mhz_med"]),
            "P_iso_w": float(pt["P_iso_w_med"]),
            "B_TX_gbs": float(pt["B_TX_gbs_mean"]),
            "B_RX_gbs": float(pt["B_RX_gbs_mean"]),
        }
        pr_v2 = predict_c4_v2(obs_in, p2, c2)
        pr_v1 = predict_c4_v1_exact(obs_in, p1, c1)
        b_comp_iso = (obs_in["D_comp_bytes"] / (obs_in["t_iso_ms"] * 1e-3)) / 1e9
        s_ah1 = 100.0 * max(0.0, b_comp_iso / max(1e-6, B_hbm_peak - (obs_in["B_TX_gbs"] + obs_in["B_RX_gbs"])) - 1.0)

        ow = float(pt["obs_wall_pct_med"])
        oc = float(pt["obs_cycle_pct_med"])
        ow_60.append(ow); oc_60.append(oc); tiso_60.append(obs_in["t_iso_ms"])
        v2_w_60.append(pr_v2["s_wall_pct"]); v2_c_60.append(pr_v2["s_cycle_pct"])
        v1_w_60.append(pr_v1["s_wall_pct"]); v1_c_60.append(pr_v1["s_cycle_pct"])
        ah1_60.append(s_ah1); const4_60.append(4.0)

        for s in range(5):
            per_seed_obs_w[s].append(float(pt["per_seed_obs_wall_pct"][s]))
            per_seed_v2_w[s].append(pr_v2["s_wall_pct"])
            per_seed_ah1_w[s].append(s_ah1)

        ab_pt = {}
        for ab in ablation_names:
            r = predict_c4_v2(obs_in, p2, c2, ablations={ab: True})
            ab_v2_w[ab].append(r["s_wall_pct"])
            ab_v2_c[ab].append(r["s_cycle_pct"])
            ab_pt[ab] = {"s_wall_pct": r["s_wall_pct"], "s_cycle_pct": r["s_cycle_pct"]}

        for ab in v1_ablation_names:
            r1 = predict_c4_v1_exact(obs_in, p1, c1, ablations={ab: True})
            ab_v1_w[ab].append(r1["s_wall_pct"])
            ab_v1_c[ab].append(r1["s_cycle_pct"])

        points_eval.append({
            "shape": pt["shape"], "N": N, "K": K, "prec": prec, "M": M,
            "w_mat_mib": w_mat_mib, "t_iso_ms_med": obs_in["t_iso_ms"],
            "obs_wall_pct_med": ow, "obs_cycle_pct_med": oc,
            "pred_c4v2_wall_pct": pr_v2["s_wall_pct"], "pred_c4v2_cycle_pct": pr_v2["s_cycle_pct"],
            "pred_c4v2_phi_reload": pr_v2["phi_reload"],
            "pred_c4v1_wall_pct": pr_v1["s_wall_pct"], "pred_c4v1_cycle_pct": pr_v1["s_cycle_pct"],
            "pred_ah1_wall_pct": s_ah1,
            "ablations_v2": ab_pt,
        })

    m_v2 = compute_full_metrics(ow_60, v2_w_60, oc_60, v2_c_60, tiso_60)
    m_v1 = compute_full_metrics(ow_60, v1_w_60, oc_60, v1_c_60, tiso_60)
    m_ah1 = compute_full_metrics(ow_60, ah1_60, oc_60, ah1_60, tiso_60)
    m_const4 = compute_full_metrics(ow_60, const4_60, oc_60, const4_60, tiso_60)

    # FIXED BUG R-REP01: pass EACH ablation's OWN predicted cycle slowdown ab_v2_c[ab] (NOT full v2_c_60)!
    m_abls_v2 = {
        ab: compute_full_metrics(ow_60, ab_v2_w[ab], oc_60, ab_v2_c[ab], tiso_60)
        for ab in ablation_names
    }
    m_abls_v1_fixed = {
        ab: compute_full_metrics(ow_60, ab_v1_w[ab], oc_60, ab_v1_c[ab], tiso_60)
        for ab in v1_ablation_names
    }

    # Regression guard against R-REP01: verify no_Ch1_dir genuinely alters Cycle MAPE!
    assert abs(m_abls_v2["no_Ch1_dir"]["cycle_runtime_mape_pct"] - m_v2["cycle_runtime_mape_pct"]) > 0.5, (
        "R-REP01 GUARD FAILED: no_Ch1_dir did not change cycle_runtime_mape_pct!"
    )
    assert abs(m_abls_v1_fixed["no_Ch1_dir"]["cycle_runtime_mape_pct"] - m_v1["cycle_runtime_mape_pct"]) > 0.5, (
        "R-REP01 GUARD FAILED on v1 fixed ablations!"
    )

    # Breakdown by precision and M
    by_prec = {}
    for prc in ["BF16", "FP8", "NVFP4"]:
        idx = [i for i, p in enumerate(points_eval) if p["prec"] == prc]
        by_prec[prc] = compute_full_metrics(
            [ow_60[i] for i in idx], [v2_w_60[i] for i in idx],
            [oc_60[i] for i in idx], [v2_c_60[i] for i in idx],
            [tiso_60[i] for i in idx],
        )

    # 10,000-resample bootstrap 95% CIs across the 60 held-out points
    rng_b = np.random.default_rng(4242)
    tw_obs = 1.0 + np.array(ow_60) / 100.0
    err_v2 = 100.0 * np.abs(tw_obs - (1.0 + np.array(v2_w_60) / 100.0)) / tw_obs
    err_v1 = 100.0 * np.abs(tw_obs - (1.0 + np.array(v1_w_60) / 100.0)) / tw_obs
    err_ah1 = 100.0 * np.abs(tw_obs - (1.0 + np.array(ah1_60) / 100.0)) / tw_obs
    idx_b = rng_b.integers(0, 60, size=(10000, 60))
    v2_mape_b = np.mean(err_v2[idx_b], axis=1)
    imp_vs_ah1_b = np.mean(err_ah1[idx_b] - err_v2[idx_b], axis=1)
    imp_vs_v1_b = np.mean(err_v1[idx_b] - err_v2[idx_b], axis=1)

    per_seed_summary = []
    for s in range(5):
        ms_v2 = compute_full_metrics(per_seed_obs_w[s], per_seed_v2_w[s], oc_60, v2_c_60, tiso_60)
        ms_ah1 = compute_full_metrics(per_seed_obs_w[s], per_seed_ah1_w[s], oc_60, ah1_60, tiso_60)
        per_seed_summary.append({
            "seed": s,
            "c4v2_heldout_wall_mape_pct": ms_v2["wall_runtime_mape_pct"],
            "c4v2_heldout_wall_r2": ms_v2["wall_slowdown_r2"],
            "ah1_heldout_wall_mape_pct": ms_ah1["wall_runtime_mape_pct"],
            "c4v2_vs_ah1_improvement_pp": ms_ah1["wall_runtime_mape_pct"] - ms_v2["wall_runtime_mape_pct"],
        })

    out = {
        "experiment": "R3-B_heldout_60pt_c4_roofline_v2_validation",
        "zero_leakage_verified": True,
        "r_rep01_ablation_bug_fixed": True,
        "frozen_v2_sha256": chk_v2,
        "frozen_v1_sha256": v1_doc["params_sha256"],
        "n_heldout_points": 60,
        "summary_models": {
            "C4_Roofline_v2": m_v2,
            "C4_Roofline_v1": m_v1,
            "Baseline_AH1_Linear_HBM": m_ah1,
            "Baseline_Naive_Const4": m_const4,
            "ablations_v2": m_abls_v2,
            "ablations_v1_fixed": m_abls_v1_fixed,
            "by_precision_v2": by_prec,
            "c4v2_vs_ah1_mape_improvement_pp": m_ah1["wall_runtime_mape_pct"] - m_v2["wall_runtime_mape_pct"],
            "c4v2_vs_v1_mape_improvement_pp": m_v1["wall_runtime_mape_pct"] - m_v2["wall_runtime_mape_pct"],
            "bootstrap_95ci_c4v2_mape_pct": [float(np.percentile(v2_mape_b, 2.5)), float(np.percentile(v2_mape_b, 97.5))],
            "bootstrap_95ci_vs_ah1_pp": [float(np.percentile(imp_vs_ah1_b, 2.5)), float(np.percentile(imp_vs_ah1_b, 97.5))],
            "bootstrap_95ci_vs_v1_pp": [float(np.percentile(imp_vs_v1_b, 2.5)), float(np.percentile(imp_vs_v1_b, 97.5))],
        },
        "per_seed_summary": per_seed_summary,
        "points_60": points_eval,
    }
    out_path = os.path.join(OUT_DIR, "r3b_heldout_v2_validation.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== R3-B STRICT OUT-OF-SAMPLE HELD-OUT LLM VALIDATION (60 POINTS) ===", flush=True)
    def fmt(name, m):
        print(
            f"  {name:24s}: Wall MAPE={m['wall_runtime_mape_pct']:5.2f}% (MAE={m['wall_slowdown_mae_pp']:5.2f}pp) "
            f"Wall R^2={m['wall_slowdown_r2']:+7.4f} (r={m['wall_pearson_r']:+.3f}, rho={m['wall_spearman_rho']:+.3f}) | "
            f"Cyc MAPE={m['cycle_runtime_mape_pct']:5.2f}% Cyc R^2={m['cycle_slowdown_r2']:+7.4f}",
            flush=True,
        )
    fmt("C4-Roofline v2 (Full)", m_v2)
    fmt("C4-Roofline v1 (R2)", m_v1)
    fmt("Baseline AH1 Linear HBM", m_ah1)
    fmt("Baseline Naive Const-4%", m_const4)
    print("  --- Fixed v2 Ablations (Cycle MAPE independently recomputed!) ---", flush=True)
    for ab in ablation_names:
        fmt(f"v2 w/o {ab}", m_abls_v2[ab])
    print("  --- Breakdown by Precision (v2) ---", flush=True)
    for prc in ["BF16", "FP8", "NVFP4"]:
        fmt(f"v2 {prc}", by_prec[prc])


if __name__ == "__main__":
    main()
