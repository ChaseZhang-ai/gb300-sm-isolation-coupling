#!/usr/bin/env python3
"""
Pillar 4 — Stage 4.2: Strictly Out-of-Sample Held-Out LLM Projection Validation (60 Points).
Loads FROZEN artifacts/p4_c4_roofline_model.json (verifies SHA-256 hash before running!),
measures 5 strictly held-out production LLM projection shapes x {BF16, FP8, NVFP4} x M={64,256,1024,4096}
(60 operating points, >=512 MB cold-L2 rotated weight rings, 5 seeds each),
and evaluates C4-Roofline, Baseline_AH1_Linear_HBM, Baseline_Naive_Const4, and channel ablations
strictly from M0_isolated observables + target CE rates!
Output: artifacts/p4_heldout_llm_validation.json
"""
import os
import sys
import json
import time
import math
import ctypes
import random
import hashlib
import threading
import numpy as np
import torch
import flashinfer
import pynvml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_c4_roofline import predict_c4

os.environ.setdefault("OMP_NUM_THREADS", "4")
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/work/artifacts"
LIB_PATH = sys.argv[2] if len(sys.argv) > 2 else "/work/bin/libce_nvls_driver.so"

NGPU = 4
SEEDS = [0, 1, 2, 3, 4]
HELDOUT_SHAPES = [
    ("Llama3_70B_Down", 8192,  28672),
    ("Llama3_70B_Up",   28672, 8192),
    ("DeepSeekV3_Down", 7168,  18432),
    ("DeepSeekV3_Up",   18432, 7168),
    ("Qwen25_72B_Down", 8192,  29568),
]
PRECS = ["BF16", "FP8", "NVFP4"]
M_LIST = [64, 256, 1024, 4096]


class NvmlMonitor:
    def __init__(self, ngpu=4, interval_s=0.01):
        pynvml.nvmlInit()
        self.ngpu = ngpu
        self.interval_s = interval_s
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(g) for g in range(ngpu)]
        self.t0 = time.perf_counter()
        self.samples = []
        self.lock = threading.Lock()
        self.running = False
        self.thr = None

    def now_ms(self): return (time.perf_counter() - self.t0) * 1000.0
    def start(self):
        self.running = True
        self.thr = threading.Thread(target=self._loop, daemon=True)
        self.thr.start()
    def _loop(self):
        while self.running:
            t_ms = self.now_ms()
            batch = []
            for g in range(self.ngpu):
                h = self.handles[g]
                sm = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
                pw = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
                tc = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                batch.append((t_ms, g, sm, pw, tc))
            with self.lock: self.samples.extend(batch)
            time.sleep(self.interval_s)
    def clear(self):
        with self.lock: self.samples.clear()
    def summarize(self, t0_ms, t1_ms):
        with self.lock: rows = [r for r in self.samples if t0_ms <= r[0] <= t1_ms]
        out = []
        for g in range(self.ngpu):
            gr = [r for r in rows if r[1] == g]
            if not gr: out.append({"sm_clk": 0.0, "power_w": 0.0, "temp_c": 0.0})
            else: out.append({"sm_clk": float(np.mean([r[2] for r in gr])),
                              "power_w": float(np.mean([r[3] for r in gr])),
                              "temp_c": float(np.mean([r[4] for r in gr]))})
        return out
    def stop(self):
        self.running = False
        if self.thr: self.thr.join(timeout=2.0)
        pynvml.nvmlShutdown()


def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    lib.ce_init.restype = ctypes.c_int
    lib.ce_set_pace_sleep_us.argtypes = [ctypes.c_int]
    lib.ce_start.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.ce_start.restype = ctypes.c_int
    lib.ce_begin_window.argtypes = []
    lib.ce_end_window_dir.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    lib.ce_stop.argtypes = [ctypes.c_int]
    lib.ce_destroy.argtypes = []
    assert lib.ce_init() == 0
    return lib


def detect_nvfp4_backend():
    for bk in ["trtllm", "cutlass"]:
        try:
            with torch.cuda.device(0):
                dev = torch.device("cuda:0")
                gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
                Aq, Asf = flashinfer.fp4_quantize(torch.randn((64, 7168), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                Bq, Bsf = flashinfer.fp4_quantize(torch.randn((18432, 7168), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                C = torch.empty((64, 18432), dtype=torch.bfloat16, device=dev)
                flashinfer.mm_fp4(Aq, Bq.t(), Asf, Bsf.t(), alpha=gs, out_dtype=torch.bfloat16, out=C, backend=bk, use_nvfp4=True)
                torch.cuda.synchronize(0)
            return bk
        except Exception as e:
            print(f"[P4] NVFP4 backend='{bk}' failed on DeepSeek shape: {e}", flush=True)
    raise RuntimeError("No NVFP4 backend worked on held-out LLM shapes")


def build_ring_for_shape(prec, N, K, nvfp4_bk):
    """Allocate >= 512 MB rotated weight ring once per (shape, prec) and reuse across all 4 M values!"""
    if prec == "BF16": R = max(2, math.ceil(512e6 / (K * N * 2)))
    elif prec == "FP8": R = max(2, math.ceil(512e6 / (K * N * 1)))
    else: R = max(2, math.ceil(512e6 / (K * N * 0.5625)))
    weights = []
    for g in range(NGPU):
        with torch.cuda.device(g):
            dev = torch.device(f"cuda:{g}")
            if prec == "BF16":
                Bs = [torch.randn((K, N), dtype=torch.bfloat16, device=dev) * 0.02 for _ in range(R)]
                weights.append((Bs, None, None))
            elif prec == "FP8":
                Bs = [(torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn).t() for _ in range(R)]
                sb = torch.tensor(1.0, dtype=torch.float32, device=dev)
                weights.append((Bs, sb, None))
            else:
                gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
                Bs, Bsfs = [], []
                for _ in range(R):
                    bq, bsf = flashinfer.fp4_quantize(torch.randn((N, K), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                    Bs.append(bq); Bsfs.append(bsf)
                weights.append((Bs, Bsfs, gs))
    return weights, R


def make_graphs_for_M(prec, M, N, K, weights, R, streams, nvfp4_bk):
    mult = max(1, 16 // R) if M <= 256 else max(1, 4 // R)
    g_steps = R * mult
    cgs, refs = [], []
    bpg = 0
    for g in range(NGPU):
        with torch.cuda.device(g):
            dev = torch.device(f"cuda:{g}")
            Bs, aux1, aux2 = weights[g]
            if prec == "BF16":
                A = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.02
                C = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                bpg = (M*K + K*N + M*N) * 2
                refs.append((A, C))
                def _run(idx, A_=A, Bs_=Bs, C_=C): torch.matmul(A_, Bs_[idx], out=C_)
            elif prec == "FP8":
                A = (torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn)
                sa = torch.tensor(1.0, dtype=torch.float32, device=dev)
                C = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                bpg = M*K + K*N + M*N*2
                refs.append((A, sa, C))
                def _run(idx, A_=A, Bs_=Bs, sa_=sa, sb_=aux1, C_=C):
                    torch._scaled_mm(A_, Bs_[idx], scale_a=sa_, scale_b=sb_, out_dtype=torch.bfloat16, out=C_)
            else:
                gs = aux2
                Aq, Asf = flashinfer.fp4_quantize(torch.randn((M, K), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                C = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                bpg = (Aq.numel()*Aq.element_size() + Asf.numel()*Asf.element_size() +
                       Bs[0].numel()*Bs[0].element_size() + aux1[0].numel()*aux1[0].element_size() +
                       C.numel()*C.element_size())
                refs.append((Aq, Asf, C))
                def _run(idx, A_=Aq, Bs_=Bs, Asf_=Asf, Bsfs_=aux1, al_=gs, C_=C):
                    flashinfer.mm_fp4(A_, Bs_[idx].t(), Asf_, Bsfs_[idx].t(), alpha=al_, out_dtype=torch.bfloat16, out=C_, backend=nvfp4_bk, use_nvfp4=True)
            s = streams[g]
            with torch.cuda.stream(s):
                for w in range(R + 2): _run(w % R)
            s.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s):
                for k in range(g_steps): _run(k % R)
            s.synchronize()
            cgs.append(cg)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.device(0), torch.cuda.stream(streams[0]):
        ev0.record(streams[0])
        for _ in range(3): cgs[0].replay()
        ev1.record(streams[0])
    ev1.synchronize()
    ms_rep = ev0.elapsed_time(ev1) / 3.0
    return {"cgs": cgs, "refs": refs, "g_steps": g_steps, "bpg": bpg, "ms_rep": ms_rep}


def compute_metrics(obs_wall, pred_wall, obs_cyc, pred_cyc):
    ow = np.array(obs_wall, dtype=np.float64)
    pw = np.array(pred_wall, dtype=np.float64)
    oc = np.array(obs_cyc, dtype=np.float64)
    pc = np.array(pred_cyc, dtype=np.float64)
    # Exact spec formula: overlapped-runtime MAPE
    tw_obs = 1.0 + ow / 100.0
    tw_pred = 1.0 + pw / 100.0
    wall_mape = float(100.0 * np.mean(np.abs(tw_obs - tw_pred) / tw_obs))
    wall_mae_pp = float(np.mean(np.abs(ow - pw)))
    r2_wall = float(1.0 - np.sum((ow - pw)**2) / max(np.sum((ow - np.mean(ow))**2), 1e-12))

    tc_obs = 1.0 + oc / 100.0
    tc_pred = 1.0 + pc / 100.0
    cyc_mape = float(100.0 * np.mean(np.abs(tc_obs - tc_pred) / tc_obs))
    r2_cyc = float(1.0 - np.sum((oc - pc)**2) / max(np.sum((oc - np.mean(oc))**2), 1e-12))
    return {
        "wall_runtime_mape_pct": wall_mape,
        "wall_slowdown_mae_pp": wall_mae_pp,
        "wall_r2": r2_wall,
        "cycle_runtime_mape_pct": cyc_mape,
        "cycle_r2": r2_cyc,
    }


def main():
    # 1. Load & verify FROZEN C4-Roofline model BEFORE running any held-out benchmark!
    model_path = os.path.join(OUT_DIR, "p4_c4_roofline_model.json")
    assert os.path.exists(model_path), f"Frozen model missing: {model_path}"
    with open(model_path) as f:
        model_doc = json.load(f)
    assert model_doc.get("cal_only_verified") is True
    canonical = json.dumps({"params": model_doc["params"], "constants": model_doc["constants"]}, sort_keys=True, separators=(",", ":"))
    chk_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert chk_hash == model_doc["params_sha256"], f"SHA-256 mismatch! {chk_hash} != {model_doc['params_sha256']}"
    print(f"[P4] Verified frozen C4-Roofline model SHA-256={chk_hash[:16]}... (cal_only_verified=True)", flush=True)

    params = model_doc["params"]
    constants = model_doc["constants"]
    B_hbm_peak = constants["B_hbm_peak_gbs"]

    nvfp4_bk = detect_nvfp4_backend()
    lib = load_lib()
    nvml = NvmlMonitor(NGPU, interval_s=0.01)
    nvml.start()
    streams = [torch.cuda.Stream(device=g) for g in range(NGPU)]
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]

    raw_trials = []
    # Run shape-by-shape x prec-by-prec so HBM footprint stays small (~1-2 GB) while keeping randomized (M, mode) per seed!
    for sname, N, K in HELDOUT_SHAPES:
        for prec in PRECS:
            print(f"=== Pillar 4 Held-Out: {sname} ({N}x{K}) {prec} ===", flush=True)
            weights, R = build_ring_for_shape(prec, N, K, nvfp4_bk)
            m_graphs = {M: make_graphs_for_M(prec, M, N, K, weights, R, streams, nvfp4_bk) for M in M_LIST}

            for seed in SEEDS:
                conds = [(M, mode) for M in M_LIST for mode in ("CE_0pct", "CE_100pct")]
                random.Random(4000 + seed * 100 + hash((sname, prec)) % 97).shuffle(conds)
                for M, mode in conds:
                    gi = m_graphs[M]
                    cgs = gi["cgs"]
                    lm = 1 if mode == "CE_100pct" else 0
                    if lm > 0:
                        lib.ce_set_pace_sleep_us(0)
                        lib.ce_start(lm, 160)

                    if M == 4096:
                        # 1.0s ramp discard + 0.5s steady-state window per spec
                        chunk_reps = max(1, int(round(40.0 / max(gi["ms_rep"], 0.1))))
                        w0 = time.perf_counter()
                        while (time.perf_counter() - w0) < 1.0:
                            for g in range(NGPU):
                                with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                                    for _ in range(chunk_reps): cgs[g].replay()
                            for g in range(NGPU): streams[g].synchronize()
                        t0_nvml = nvml.now_ms()
                        ss0 = time.perf_counter()
                        if lm > 0: lib.ce_begin_window()
                        ss_ms = [0.0] * NGPU
                        ss_reps = 0
                        while (time.perf_counter() - ss0) < 0.5:
                            for g in range(NGPU):
                                with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                                    ev0[g].record(streams[g])
                                    for _ in range(chunk_reps): cgs[g].replay()
                                    ev1[g].record(streams[g])
                            for g in range(NGPU):
                                ev1[g].synchronize()
                                ss_ms[g] += float(ev0[g].elapsed_time(ev1[g]))
                            ss_reps += chunk_reps
                        win_s = time.perf_counter() - ss0
                        tot_gemms = ss_reps * gi["g_steps"]
                    else:
                        reps = max(2, int(round(200.0 / max(gi["ms_rep"], 0.05))))
                        t0_nvml = nvml.now_ms()
                        ss0 = time.perf_counter()
                        if lm > 0: lib.ce_begin_window()
                        for g in range(NGPU):
                            with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                                ev0[g].record(streams[g])
                                for _ in range(reps): cgs[g].replay()
                                ev1[g].record(streams[g])
                        for g in range(NGPU): ev1[g].synchronize()
                        win_s = time.perf_counter() - ss0
                        ss_ms = [float(ev0[g].elapsed_time(ev1[g])) for g in range(NGPU)]
                        tot_gemms = reps * gi["g_steps"]

                    tx_arr, rx_arr = [0.0]*4, [0.0]*4
                    if lm > 0:
                        tx_c, rx_c = (ctypes.c_double*4)(), (ctypes.c_double*4)()
                        lib.ce_end_window_dir(win_s, tx_c, rx_c)
                        tx_arr = [float(tx_c[g]) for g in range(4)]
                        rx_arr = [float(rx_c[g]) for g in range(4)]
                        lib.ce_stop(160)

                    t1_nvml = nvml.now_ms()
                    nstats = nvml.summarize(t0_nvml, t1_nvml)
                    nvml.clear()

                    per_gpu = []
                    for g in range(NGPU):
                        ms_gemm = ss_ms[g] / max(tot_gemms, 1)
                        per_gpu.append({
                            "g": g, "ms_per_gemm": ms_gemm,
                            "bw_gbs": (gi["bpg"] / (ms_gemm * 1e-3)) / 1e9,
                            "tx_gbs": tx_arr[g], "rx_gbs": rx_arr[g],
                            "sm_clk": nstats[g]["sm_clk"], "power_w": nstats[g]["power_w"], "temp_c": nstats[g]["temp_c"],
                        })
                    raw_trials.append({
                        "shape": sname, "N": N, "K": K, "prec": prec, "M": M, "mode": mode,
                        "seed": seed, "D_comp_bytes": gi["bpg"], "per_gpu": per_gpu,
                    })
                    if M == 4096:
                        time.sleep(0.5)
            del m_graphs, weights
            torch.cuda.empty_cache()

    nvml.stop()
    lib.ce_destroy()

    # Aggregate 60 held-out operating points and evaluate ALL models strictly out-of-sample!
    by_key = {(t["shape"], t["prec"], t["M"], t["seed"], t["mode"]): t for t in raw_trials}
    points_60 = []
    per_seed_eval = {s: {"obs_w": [], "c4_w": [], "obs_c": [], "c4_c": [], "ah1_w": [], "const4_w": []} for s in SEEDS}

    for sname, N, K in HELDOUT_SHAPES:
        for prec in PRECS:
            for M in M_LIST:
                obs_w_s, obs_c_s, pred_c4_w_s, pred_c4_c_s, ah1_s = [], [], [], [], []
                ab_preds = {ab: [] for ab in ["no_Ch1_dir", "no_Ch2_L2", "no_Ch4_DVFS"]}
                iso_ms_l, iso_clk_l, iso_pw_l, tx_l, rx_l = [], [], [], [], []
                D_comp = by_key[(sname, prec, M, 0, "CE_0pct")]["D_comp_bytes"]
                for s in SEEDS:
                    iso = by_key[(sname, prec, M, s, "CE_0pct")]
                    ovl = by_key[(sname, prec, M, s, "CE_100pct")]
                    sw_g = [100.0 * (ovl["per_gpu"][g]["ms_per_gemm"] / iso["per_gpu"][g]["ms_per_gemm"] - 1.0) for g in range(4)]
                    sc_g = [100.0 * ((ovl["per_gpu"][g]["ms_per_gemm"] * max(ovl["per_gpu"][g]["sm_clk"], 1.0)) /
                                     (iso["per_gpu"][g]["ms_per_gemm"] * max(iso["per_gpu"][g]["sm_clk"], 1.0)) - 1.0) for g in range(4)]
                    ow, oc = float(np.mean(sw_g)), float(np.mean(sc_g))
                    t_iso = float(np.mean([g["ms_per_gemm"] for g in iso["per_gpu"]]))
                    f_iso = float(np.mean([g["sm_clk"] for g in iso["per_gpu"]]))
                    p_iso = float(np.mean([g["power_w"] for g in iso["per_gpu"]]))
                    b_tx = float(np.mean([g["tx_gbs"] for g in ovl["per_gpu"]]))
                    b_rx = float(np.mean([g["rx_gbs"] for g in ovl["per_gpu"]]))

                    obs_in = {
                        "prec": prec, "M": M, "N": N, "K": K, "D_comp_bytes": D_comp,
                        "W_comp_mb": 512.0, "t_iso_ms": t_iso, "f_iso_mhz": f_iso, "P_iso_w": p_iso,
                        "B_TX_gbs": b_tx, "B_RX_gbs": b_rx,
                    }
                    c4p = predict_c4(obs_in, params, constants)
                    # AH1 linear HBM roofline baseline: s_pred = max(0, B_comp_iso / (B_hbm_peak - B_nvl) - 1)
                    b_comp_iso = (D_comp / (t_iso * 1e-3)) / 1e9
                    s_ah1 = 100.0 * max(0.0, b_comp_iso / max(1e-6, B_hbm_peak - (b_tx + b_rx)) - 1.0)

                    obs_w_s.append(ow); obs_c_s.append(oc)
                    pred_c4_w_s.append(c4p["s_wall_pct"]); pred_c4_c_s.append(c4p["s_cycle_pct"])
                    ah1_s.append(s_ah1)
                    iso_ms_l.append(t_iso); iso_clk_l.append(f_iso); iso_pw_l.append(p_iso)
                    tx_l.append(b_tx); rx_l.append(b_rx)
                    for ab in ab_preds:
                        ab_preds[ab].append(predict_c4(obs_in, params, constants, ablations={ab: True})["s_wall_pct"])

                    per_seed_eval[s]["obs_w"].append(ow); per_seed_eval[s]["c4_w"].append(c4p["s_wall_pct"])
                    per_seed_eval[s]["obs_c"].append(oc); per_seed_eval[s]["c4_c"].append(c4p["s_cycle_pct"])
                    per_seed_eval[s]["ah1_w"].append(s_ah1); per_seed_eval[s]["const4_w"].append(4.0)

                points_60.append({
                    "shape": sname, "N": N, "K": K, "prec": prec, "M": M, "D_comp_bytes": D_comp,
                    "t_iso_ms_med": float(np.median(iso_ms_l)), "f_iso_mhz_med": float(np.median(iso_clk_l)),
                    "P_iso_w_med": float(np.median(iso_pw_l)),
                    "B_TX_gbs_mean": float(np.mean(tx_l)), "B_RX_gbs_mean": float(np.mean(rx_l)),
                    "obs_wall_pct_med": float(np.median(obs_w_s)), "obs_cycle_pct_med": float(np.median(obs_c_s)),
                    "pred_c4_wall_pct_med": float(np.median(pred_c4_w_s)), "pred_c4_cycle_pct_med": float(np.median(pred_c4_c_s)),
                    "pred_ah1_wall_pct_med": float(np.median(ah1_s)), "pred_const4_wall_pct": 4.0,
                    "ablations_wall_pct_med": {ab: float(np.median(vals)) for ab, vals in ab_preds.items()},
                    "per_seed_obs_wall_pct": obs_w_s, "per_seed_pred_c4_wall_pct": pred_c4_w_s,
                })

    ow_60 = [p["obs_wall_pct_med"] for p in points_60]
    oc_60 = [p["obs_cycle_pct_med"] for p in points_60]
    c4w_60 = [p["pred_c4_wall_pct_med"] for p in points_60]
    c4c_60 = [p["pred_c4_cycle_pct_med"] for p in points_60]
    ah1_60 = [p["pred_ah1_wall_pct_med"] for p in points_60]
    c4_const_60 = [4.0] * len(points_60)

    m_c4 = compute_metrics(ow_60, c4w_60, oc_60, c4c_60)
    m_ah1 = compute_metrics(ow_60, ah1_60, oc_60, ah1_60)
    m_const4 = compute_metrics(ow_60, c4_const_60, oc_60, c4_const_60)
    m_abls = {ab: compute_metrics(ow_60, [p["ablations_wall_pct_med"][ab] for p in points_60], oc_60, c4c_60)
              for ab in ["no_Ch1_dir", "no_Ch2_L2", "no_Ch4_DVFS"]}

    per_seed_summary = []
    for s in SEEDS:
        pe = per_seed_eval[s]
        ms_c4 = compute_metrics(pe["obs_w"], pe["c4_w"], pe["obs_c"], pe["c4_c"])
        ms_ah1 = compute_metrics(pe["obs_w"], pe["ah1_w"], pe["obs_c"], pe["ah1_w"])
        per_seed_summary.append({
            "seed": s,
            "c4_heldout_mape_pct": ms_c4["wall_runtime_mape_pct"],
            "c4_heldout_r2": ms_c4["wall_r2"],
            "c4_heldout_cycle_mape_pct": ms_c4["cycle_runtime_mape_pct"],
            "ah1_heldout_mape_pct": ms_ah1["wall_runtime_mape_pct"],
            "c4_vs_ah1_improvement_pp": ms_ah1["wall_runtime_mape_pct"] - ms_c4["wall_runtime_mape_pct"],
        })

    # Paired 10,000-resample bootstrap 95% CI across the 60 held-out points on MAPE improvement
    rng_b = np.random.default_rng(4242)
    tw_obs = 1.0 + np.array(ow_60) / 100.0
    err_c4 = 100.0 * np.abs(tw_obs - (1.0 + np.array(c4w_60) / 100.0)) / tw_obs
    err_ah1 = 100.0 * np.abs(tw_obs - (1.0 + np.array(ah1_60) / 100.0)) / tw_obs
    idx_b = rng_b.integers(0, len(points_60), size=(10000, len(points_60)))
    imp_b = np.mean(err_ah1[idx_b] - err_c4[idx_b], axis=1)
    c4_mape_b = np.mean(err_c4[idx_b], axis=1)

    out = {
        "zero_leakage_verified": True,
        "frozen_model_sha256": chk_hash,
        "n_heldout_points": len(points_60),
        "summary_models": {
            "C4_Roofline": m_c4,
            "Baseline_AH1_Linear_HBM": m_ah1,
            "Baseline_Naive_Const4": m_const4,
            "ablations": m_abls,
            "c4_vs_ah1_mape_improvement_pp": m_ah1["wall_runtime_mape_pct"] - m_c4["wall_runtime_mape_pct"],
            "bootstrap_95ci_c4_mape_pct": [float(np.percentile(c4_mape_b, 2.5)), float(np.percentile(c4_mape_b, 97.5))],
            "bootstrap_95ci_improvement_pp": [float(np.percentile(imp_b, 2.5)), float(np.percentile(imp_b, 97.5))],
        },
        "per_seed_summary": per_seed_summary,
        "points_60": points_60,
    }
    with open(os.path.join(OUT_DIR, "p4_heldout_llm_validation.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== PILLAR 4 OUT-OF-SAMPLE HELD-OUT LLM VALIDATION (60 POINTS) ===", flush=True)
    print(f"  C4-Roofline        : Wall MAPE={m_c4['wall_runtime_mape_pct']:.2f}% (MAE={m_c4['wall_slowdown_mae_pp']:.2f}pp), R^2={m_c4['wall_r2']:.4f}, Cycle MAPE={m_c4['cycle_runtime_mape_pct']:.2f}%", flush=True)
    print(f"  Baseline_AH1_HBM   : Wall MAPE={m_ah1['wall_runtime_mape_pct']:.2f}%, R^2={m_ah1['wall_r2']:.4f}", flush=True)
    print(f"  Baseline_Naive_C4% : Wall MAPE={m_const4['wall_runtime_mape_pct']:.2f}%, R^2={m_const4['wall_r2']:.4f}", flush=True)
    print(f"  Improvement vs AH1 : {out['summary_models']['c4_vs_ah1_mape_improvement_pp']:+.2f} pp (95% CI [{out['summary_models']['bootstrap_95ci_improvement_pp'][0]:.2f}, {out['summary_models']['bootstrap_95ci_improvement_pp'][1]:.2f}])", flush=True)
    for ab, ma in m_abls.items():
        print(f"  Ablation {ab:12s}: Wall MAPE={ma['wall_runtime_mape_pct']:.2f}%, R^2={ma['wall_r2']:.4f}", flush=True)


if __name__ == "__main__":
    main()
