#!/usr/bin/env python3
"""
Round 03 — Experiment R3-B Part 1 (AC2 / R-M02):
Strictly Synthetic Non-LLM NVFP4 Per-Die L2 Weight-Size Sweep + Wide-Matrix Controls.

ZERO overlap with the 5 held-out production LLM shapes:
  FORBIDDEN held-out (N, K): (8192, 28672), (28672, 8192), (7168, 18432), (18432, 7168), (8192, 29568)

Synthetic shapes tested:
  1. NVFP4 Per-Die L2 Sweep:
     K = 8192, N in {4096, 6144, 8192, 10240, 12288, 14336, 16384, 20480, 24576}
     (W_mat = 18.0 to 108.0 MiB binary / 18.9 to 113.2 MB decimal, cleanly crossing
      GB300's 64.625 MiB per-die L2 boundary between N=14336 (63.0 MiB) and N=16384 (72.0 MiB)!)
     at M in {256, 1024, 4096} under CE_0pct, CE_TX_only, CE_RX_only, CE_Bidir_full (5 seeds, >=512 MiB ring).
  2. FP8 2-CTA Control (same K=8192, N in {8192, 16384} at M in {64, 256, 1024, 4096})
     under CE_0pct, CE_TX_only, CE_RX_only, CE_Bidir_full (5 seeds).
  3. BF16 Wide-Matrix Near-Peak HBM Control (K=8192, N=16384 at M=64)
     under CE_0pct, CE_TX_only, CE_RX_only, CE_Bidir_full (5 seeds).

Output:
  artifacts/r3b_nvfp4_perdie_l2_sweep.json
"""
import os
import sys
import json
import time
import math
import ctypes
import random
import threading
import numpy as np
import torch
import flashinfer
import pynvml

os.environ.setdefault("OMP_NUM_THREADS", "4")
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/work/artifacts"
LIB_PATH = sys.argv[2] if len(sys.argv) > 2 else "/work/bin/libce_nvls_driver_r3.so"
os.makedirs(OUT_DIR, exist_ok=True)

NGPU = 4
SEEDS = [0, 1, 2, 3, 4]
K_SYN = 8192
NVFP4_N_SWEEP = [4096, 6144, 8192, 10240, 12288, 14336, 16384, 20480, 24576]
NVFP4_M_LIST = [256, 1024, 4096]
FP8_CTRL_N = [8192, 16384]
FP8_CTRL_M = [64, 256, 1024, 4096]
BF16_CTRL_N = [16384]
BF16_CTRL_M = [64]

FORBIDDEN_HELDOUT_SHAPES = {
    (8192, 28672), (28672, 8192),
    (7168, 18432), (18432, 7168),
    (8192, 29568), (29568, 8192),
}


def verify_zero_overlap():
    for N in set(NVFP4_N_SWEEP + FP8_CTRL_N + BF16_CTRL_N):
        assert (N, K_SYN) not in FORBIDDEN_HELDOUT_SHAPES, f"LEAKAGE DETECTED: ({N}, {K_SYN})"
        assert (K_SYN, N) not in FORBIDDEN_HELDOUT_SHAPES, f"LEAKAGE DETECTED: ({K_SYN}, {N})"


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

    def now_ms(self):
        return (time.perf_counter() - self.t0) * 1000.0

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
            with self.lock:
                self.samples.extend(batch)
            time.sleep(self.interval_s)

    def clear(self):
        with self.lock:
            self.samples.clear()

    def summarize(self, t0_ms, t1_ms):
        with self.lock:
            rows = [r for r in self.samples if t0_ms <= r[0] <= t1_ms]
        out = []
        for g in range(self.ngpu):
            gr = [r for r in rows if r[1] == g]
            if not gr:
                out.append({"sm_clk": 0.0, "power_w": 0.0, "temp_c": 0.0})
            else:
                out.append({
                    "sm_clk": float(np.mean([r[2] for r in gr])),
                    "power_w": float(np.mean([r[3] for r in gr])),
                    "temp_c": float(np.mean([r[4] for r in gr])),
                })
        return out

    def stop(self):
        self.running = False
        if self.thr is not None:
            self.thr.join(timeout=2.0)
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
                Aq, Asf = flashinfer.fp4_quantize(torch.randn((256, 8192), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                Bq, Bsf = flashinfer.fp4_quantize(torch.randn((16384, 8192), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                C = torch.empty((256, 16384), dtype=torch.bfloat16, device=dev)
                flashinfer.mm_fp4(Aq, Bq.t(), Asf, Bsf.t(), alpha=gs, out_dtype=torch.bfloat16, out=C, backend=bk, use_nvfp4=True)
                torch.cuda.synchronize(0)
            return bk
        except Exception as e:
            print(f"[R3-B] NVFP4 backend='{bk}' failed: {e}", flush=True)
    raise RuntimeError("No NVFP4 backend worked")


def build_ring(prec, N, K, nvfp4_bk):
    if prec == "BF16":
        w_bytes = K * N * 2
    elif prec == "FP8":
        w_bytes = K * N * 1
    else:
        w_bytes = int(K * N * 0.5625)
    R = max(2, math.ceil((512 * 1024 * 1024) / max(w_bytes, 1)))
    weights = []
    actual_w_bytes = w_bytes
    for g in range(NGPU):
        with torch.cuda.device(g):
            dev = torch.device(f"cuda:{g}")
            if prec == "BF16":
                Bs = [torch.randn((K, N), dtype=torch.bfloat16, device=dev) * 0.02 for _ in range(R)]
                actual_w_bytes = Bs[0].numel() * Bs[0].element_size()
                weights.append((Bs, None, None))
            elif prec == "FP8":
                Bs = [(torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn).t() for _ in range(R)]
                sb = torch.tensor(1.0, dtype=torch.float32, device=dev)
                actual_w_bytes = Bs[0].numel() * Bs[0].element_size()
                weights.append((Bs, sb, None))
            else:
                gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
                Bs, Bsfs = [], []
                for _ in range(R):
                    bq, bsf = flashinfer.fp4_quantize(torch.randn((N, K), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                    Bs.append(bq); Bsfs.append(bsf)
                actual_w_bytes = Bs[0].numel() * Bs[0].element_size() + Bsfs[0].numel() * Bsfs[0].element_size()
                weights.append((Bs, Bsfs, gs))
    return weights, R, actual_w_bytes


def make_graphs(prec, M, N, K, weights, R, streams, nvfp4_bk):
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
                for w in range(R + 2):
                    _run(w % R)
            s.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s):
                for k in range(g_steps):
                    _run(k % R)
            s.synchronize()
            cgs.append(cg)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.device(0), torch.cuda.stream(streams[0]):
        ev0.record(streams[0])
        for _ in range(3):
            cgs[0].replay()
        ev1.record(streams[0])
    ev1.synchronize()
    ms_rep = ev0.elapsed_time(ev1) / 3.0
    return {"cgs": cgs, "refs": refs, "g_steps": g_steps, "bpg": bpg, "ms_rep": ms_rep}


def main():
    verify_zero_overlap()
    nvfp4_bk = detect_nvfp4_backend()
    print(f"[R3-B] Zero-overlap verified | NVFP4 backend = {nvfp4_bk}", flush=True)

    lib = load_lib()
    nvml = NvmlMonitor(NGPU, interval_s=0.01)
    nvml.start()
    streams = [torch.cuda.Stream(device=g) for g in range(NGPU)]
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]

    # Build workload plan: list of (prec, N, K, M_list)
    plan = []
    for N in NVFP4_N_SWEEP:
        plan.append(("NVFP4", N, K_SYN, NVFP4_M_LIST))
    for N in FP8_CTRL_N:
        plan.append(("FP8", N, K_SYN, FP8_CTRL_M))
    for N in BF16_CTRL_N:
        plan.append(("BF16", N, K_SYN, BF16_CTRL_M))

    # Physical modes: CE_0pct (0), CE_UNIDIR_A (4: GPU0,2=TX, GPU1,3=RX), CE_UNIDIR_B (5: GPU1,3=TX, GPU0,2=RX), CE_Bidir_full (1)
    run_modes = [("CE_0pct", 0), ("CE_UNIDIR_A", 4), ("CE_UNIDIR_B", 5), ("CE_Bidir_full", 1)]
    raw_trials = []
    w_meta = {}

    for prec, N, K, m_list in plan:
        print(f"=== R3-B Synthetic: {prec:5s} N={N:5d} K={K} M={m_list} ===", flush=True)
        weights, R, w_bytes = build_ring(prec, N, K, nvfp4_bk)
        w_meta[(prec, N, K)] = {
            "R": R,
            "w_mat_bytes": int(w_bytes),
            "w_mat_mib": float(w_bytes / (1024.0 * 1024.0)),
            "w_mat_mb_dec": float(w_bytes / 1e6),
            "ring_total_mib": float(R * w_bytes / (1024.0 * 1024.0)),
        }
        m_graphs = {M: make_graphs(prec, M, N, K, weights, R, streams, nvfp4_bk) for M in m_list}

        for seed in SEEDS:
            conds = [(M, mname, lm) for M in m_list for (mname, lm) in run_modes]
            random.Random(3200 + seed * 100 + N + hash(prec) % 53).shuffle(conds)
            for M, mname, lm in conds:
                gi = m_graphs[M]
                cgs = gi["cgs"]
                if lm > 0:
                    lib.ce_set_pace_sleep_us(0)
                    lib.ce_start(lm, 120)

                if M == 4096:
                    # 0.7s ramp + 0.4s steady-state
                    chunk_reps = max(1, int(round(35.0 / max(gi["ms_rep"], 0.1))))
                    w0 = time.perf_counter()
                    while (time.perf_counter() - w0) < 0.7:
                        for g in range(NGPU):
                            with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                                for _ in range(chunk_reps):
                                    cgs[g].replay()
                        for g in range(NGPU):
                            streams[g].synchronize()
                    t0_nvml = nvml.now_ms()
                    ss0 = time.perf_counter()
                    if lm > 0:
                        lib.ce_begin_window()
                    ss_ms = [0.0] * NGPU
                    ss_reps = 0
                    while (time.perf_counter() - ss0) < 0.4:
                        for g in range(NGPU):
                            with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                                ev0[g].record(streams[g])
                                for _ in range(chunk_reps):
                                    cgs[g].replay()
                                ev1[g].record(streams[g])
                        for g in range(NGPU):
                            ev1[g].synchronize()
                            ss_ms[g] += float(ev0[g].elapsed_time(ev1[g]))
                        ss_reps += chunk_reps
                    win_s = time.perf_counter() - ss0
                    tot_gemms = ss_reps * gi["g_steps"]
                else:
                    reps = max(2, int(round(160.0 / max(gi["ms_rep"], 0.05))))
                    t0_nvml = nvml.now_ms()
                    ss0 = time.perf_counter()
                    if lm > 0:
                        lib.ce_begin_window()
                    for g in range(NGPU):
                        with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                            ev0[g].record(streams[g])
                            for _ in range(reps):
                                cgs[g].replay()
                            ev1[g].record(streams[g])
                    for g in range(NGPU):
                        ev1[g].synchronize()
                    win_s = time.perf_counter() - ss0
                    ss_ms = [float(ev0[g].elapsed_time(ev1[g])) for g in range(NGPU)]
                    tot_gemms = reps * gi["g_steps"]

                tx_arr, rx_arr = [0.0]*4, [0.0]*4
                if lm > 0:
                    tx_c, rx_c = (ctypes.c_double*4)(), (ctypes.c_double*4)()
                    lib.ce_end_window_dir(win_s, tx_c, rx_c)
                    tx_arr = [float(tx_c[g]) for g in range(4)]
                    rx_arr = [float(rx_c[g]) for g in range(4)]
                    lib.ce_stop(120)

                t1_nvml = nvml.now_ms()
                nstats = nvml.summarize(t0_nvml, t1_nvml)
                nvml.clear()

                per_gpu = []
                for g in range(NGPU):
                    ms_gemm = ss_ms[g] / max(tot_gemms, 1)
                    per_gpu.append({
                        "g": g,
                        "ms_per_gemm": ms_gemm,
                        "bw_gbs": (gi["bpg"] / (ms_gemm * 1e-3)) / 1e9,
                        "tflops": (2.0 * M * N * K) / (ms_gemm * 1e-3) / 1e12,
                        "tx_gbs": tx_arr[g],
                        "rx_gbs": rx_arr[g],
                        "sm_clk": nstats[g]["sm_clk"],
                        "power_w": nstats[g]["power_w"],
                        "temp_c": nstats[g]["temp_c"],
                    })
                raw_trials.append({
                    "prec": prec, "N": N, "K": K, "M": M, "mode": mname, "seed": seed,
                    "D_comp_bytes": gi["bpg"],
                    "w_mat_bytes": w_meta[(prec, N, K)]["w_mat_bytes"],
                    "w_mat_mib": w_meta[(prec, N, K)]["w_mat_mib"],
                    "per_gpu": per_gpu,
                })
                if M == 4096:
                    time.sleep(0.35)
        del m_graphs, weights
        torch.cuda.empty_cache()

    nvml.stop()
    lib.ce_destroy()

    # Aggregate clean directional summary: CE_TX_only (from UNIDIR_A[0,2]+UNIDIR_B[1,3]), CE_RX_only (from UNIDIR_A[1,3]+UNIDIR_B[0,2]), CE_Bidir_full
    by_k = {(t["prec"], t["N"], t["K"], t["M"], t["seed"], t["mode"]): t for t in raw_trials}
    sweep_summary = []

    for prec, N, K, m_list in plan:
        wm = w_meta[(prec, N, K)]
        for M in m_list:
            D_comp = by_k[(prec, N, K, M, 0, "CE_0pct")]["D_comp_bytes"]
            iso_ms_l, iso_clk_l, iso_pw_l, iso_bw_l, iso_tf_l = [], [], [], [], []
            for s in SEEDS:
                iso = by_k[(prec, N, K, M, s, "CE_0pct")]["per_gpu"]
                iso_ms_l.append(float(np.mean([g["ms_per_gemm"] for g in iso])))
                iso_clk_l.append(float(np.mean([g["sm_clk"] for g in iso])))
                iso_pw_l.append(float(np.mean([g["power_w"] for g in iso])))
                iso_bw_l.append(float(np.mean([g["bw_gbs"] for g in iso])))
                iso_tf_l.append(float(np.mean([g["tflops"] for g in iso])))

            modes_out = {}
            for mlabel in ["CE_TX_only", "CE_RX_only", "CE_Bidir_full"]:
                sw_s, sc_s, tx_s, rx_s = [], [], [], []
                for s in SEEDS:
                    iso = by_k[(prec, N, K, M, s, "CE_0pct")]["per_gpu"]
                    if mlabel == "CE_Bidir_full":
                        ov = by_k[(prec, N, K, M, s, "CE_Bidir_full")]["per_gpu"]
                        sw_g = [100.0 * (ov[g]["ms_per_gemm"] / iso[g]["ms_per_gemm"] - 1.0) for g in range(4)]
                        sc_g = [100.0 * ((ov[g]["ms_per_gemm"] * max(ov[g]["sm_clk"], 1.0)) /
                                         (iso[g]["ms_per_gemm"] * max(iso[g]["sm_clk"], 1.0)) - 1.0) for g in range(4)]
                        tx_g = [ov[g]["tx_gbs"] for g in range(4)]
                        rx_g = [ov[g]["rx_gbs"] for g in range(4)]
                    else:
                        uA = by_k[(prec, N, K, M, s, "CE_UNIDIR_A")]["per_gpu"]
                        uB = by_k[(prec, N, K, M, s, "CE_UNIDIR_B")]["per_gpu"]
                        sw_g, sc_g, tx_g, rx_g = [], [], [], []
                        for g in range(4):
                            if mlabel == "CE_TX_only":
                                ovg = uA[g] if g in (0, 2) else uB[g]
                            else:
                                ovg = uA[g] if g in (1, 3) else uB[g]
                            sw_g.append(100.0 * (ovg["ms_per_gemm"] / iso[g]["ms_per_gemm"] - 1.0))
                            sc_g.append(100.0 * ((ovg["ms_per_gemm"] * max(ovg["sm_clk"], 1.0)) /
                                                 (iso[g]["ms_per_gemm"] * max(iso[g]["sm_clk"], 1.0)) - 1.0))
                            tx_g.append(ovg["tx_gbs"])
                            rx_g.append(ovg["rx_gbs"])
                    sw_s.append(float(np.mean(sw_g)))
                    sc_s.append(float(np.mean(sc_g)))
                    tx_s.append(float(np.mean(tx_g)))
                    rx_s.append(float(np.mean(rx_g)))
                modes_out[mlabel] = {
                    "per_seed_wall_pct": sw_s,
                    "per_seed_cycle_pct": sc_s,
                    "median_wall_pct": float(np.median(sw_s)),
                    "iqr_wall_pct": float(np.percentile(sw_s, 75) - np.percentile(sw_s, 25)),
                    "median_cycle_pct": float(np.median(sc_s)),
                    "iqr_cycle_pct": float(np.percentile(sc_s, 75) - np.percentile(sc_s, 25)),
                    "mean_tx_gbs": float(np.mean(tx_s)),
                    "mean_rx_gbs": float(np.mean(rx_s)),
                }

            entry = {
                "prec": prec, "N": N, "K": K, "M": M,
                "D_comp_bytes": int(D_comp),
                "w_mat_bytes": wm["w_mat_bytes"],
                "w_mat_mib": wm["w_mat_mib"],
                "w_mat_mb_dec": wm["w_mat_mb_dec"],
                "R_ring": wm["R"],
                "ring_total_mib": wm["ring_total_mib"],
                "t_iso_ms_med": float(np.median(iso_ms_l)),
                "f_iso_mhz_med": float(np.median(iso_clk_l)),
                "P_iso_w_med": float(np.median(iso_pw_l)),
                "iso_bw_gbs_med": float(np.median(iso_bw_l)),
                "iso_tflops_med": float(np.median(iso_tf_l)),
                "modes": modes_out,
            }
            sweep_summary.append(entry)
            bd = modes_out["CE_Bidir_full"]
            txm = modes_out["CE_TX_only"]
            rxm = modes_out["CE_RX_only"]
            print(
                f"  {prec:5s} N={N:5d} (W={wm['w_mat_mib']:5.1f}MiB) M={M:4d}: "
                f"iso={entry['t_iso_ms_med']:.4f}ms ({entry['iso_tflops_med']:.0f}TF, {entry['iso_bw_gbs_med']:.0f}GB/s) | "
                f"TX={txm['median_cycle_pct']:+5.2f}% RX={rxm['median_cycle_pct']:+5.2f}% "
                f"Bidir cyc={bd['median_cycle_pct']:+6.2f}% wall={bd['median_wall_pct']:+6.2f}%",
                flush=True,
            )

    out = {
        "experiment": "R3-B_synthetic_nvfp4_perdie_l2_sweep",
        "zero_overlap_with_heldout_llm_verified": True,
        "nvfp4_backend": nvfp4_bk,
        "l2_phys_mib": 129.25,
        "l2_per_die_mib": 64.625,
        "sweep_summary": sweep_summary,
        "raw_trials": raw_trials,
    }
    out_path = os.path.join(OUT_DIR, "r3b_nvfp4_perdie_l2_sweep.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[R3-B] Saved {out_path} ({len(sweep_summary)} points)", flush=True)


if __name__ == "__main__":
    main()
