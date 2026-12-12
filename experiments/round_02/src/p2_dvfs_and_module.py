#!/usr/bin/env python3
"""
Pillar 2 — Causal Proof of Bidirectional DVFS Coupling, NV18 Power-Tax Law,
           & 2900 W Grace+2xGB300 Module Power Budget.
  2A: CE-only NV18 power tax calibration (6 modes x 2.0s x 5 seeds)
  2B: 16 primary sustained >=6.5s conditions + 6 cool sub-TDP >=3.5s controls (5 seeds)
  2C: 2900 W Grace Socket-0 (72 pthreads pinned to CPUs 0-71) + 2xGB300 module coupling
      with simultaneous Socket-1 (GPU2+GPU3, CPUs 72-143 idle) paired in-trial controls!
  Anti-starvation: Python main launcher & NVML thread pinned strictly to Socket-1 CPUs 72 & 73,
                   and all GEMM compute runs via CUDA Graphs!
Outputs:
  artifacts/p2_dvfs_power_and_module2900w.json
  artifacts/p2_nvml_timeseries.csv
"""
import os
import sys
import csv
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
LIB_PATH = sys.argv[2] if len(sys.argv) > 2 else "/work/bin/libce_nvls_driver.so"
os.makedirs(OUT_DIR, exist_ok=True)

NGPU = 4
N_DIM = 8192
K_DIM = 8192
SEEDS = [0, 1, 2, 3, 4]


def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    lib.ce_init.restype = ctypes.c_int
    lib.ce_set_pace_sleep_us.argtypes = [ctypes.c_int]
    lib.ce_start.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.ce_start.restype = ctypes.c_int
    lib.ce_begin_window.argtypes = []
    lib.ce_end_window_dir.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    lib.ce_stop.argtypes = [ctypes.c_int]
    lib.pin_current_thread_cpu.argtypes = [ctypes.c_int]
    lib.pin_current_thread_cpu.restype = ctypes.c_int
    lib.cpu_burn_start.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.cpu_burn_start.restype = ctypes.c_int
    lib.cpu_burn_stop.argtypes = []
    lib.ce_destroy.argtypes = []
    assert lib.ce_init() == 0
    return lib


class NvmlRecorder:
    def __init__(self, lib, ngpu=4, interval_s=0.01):
        pynvml.nvmlInit()
        self.lib = lib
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
        # Pin NVML telemetry thread strictly to idle Socket 1 CPU 73
        self.lib.pin_current_thread_cpu(73)
        while self.running:
            t_ms = self.now_ms()
            batch = []
            for g in range(self.ngpu):
                h = self.handles[g]
                sm = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
                mem = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)
                pw_mw = pynvml.nvmlDeviceGetPowerUsage(h)
                tc = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                thr = pynvml.nvmlDeviceGetCurrentClocksEventReasons(h)
                batch.append((t_ms, g, sm, mem, pw_mw, tc, thr))
            with self.lock:
                self.samples.extend(batch)
            time.sleep(self.interval_s)

    def clear(self):
        with self.lock:
            self.samples.clear()

    def get_window(self, t0_ms, t1_ms):
        with self.lock:
            return [r for r in self.samples if t0_ms <= r[0] <= t1_ms]

    def summarize(self, t0_ms, t1_ms):
        rows = self.get_window(t0_ms, t1_ms)
        out = []
        for g in range(self.ngpu):
            gr = [r for r in rows if r[1] == g]
            if not gr:
                out.append({"sm_clk": 0.0, "median_sm_clk": 0.0, "sustained_mean_power_w": 0.0,
                            "peak_10ms_power_w": 0.0, "temp_c": 0.0, "temp_start_c": 0.0,
                            "throttle_frac": 0.0, "sw_power_cap_frac": 0.0, "n": 0})
                continue
            sm = [r[2] for r in gr]
            pw = [r[4] / 1000.0 for r in gr]
            tc = [r[5] for r in gr]
            thr_any = [1.0 if (r[6] & ~0x3) != 0 else 0.0 for r in gr]
            sw_pcap = [1.0 if (r[6] & 0x4) != 0 else 0.0 for r in gr]
            out.append({
                "sm_clk": float(np.mean(sm)),
                "median_sm_clk": float(np.median(sm)),
                "sustained_mean_power_w": float(np.mean(pw)),
                "peak_10ms_power_w": float(np.max(pw)),
                "temp_c": float(np.mean(tc)),
                "temp_start_c": float(tc[0]),
                "throttle_frac": float(np.mean(thr_any)),
                "sw_power_cap_frac": float(np.mean(sw_pcap)),
                "n": len(gr),
            })
        return out, rows

    def stop(self):
        self.running = False
        if self.thr is not None:
            self.thr.join(timeout=2.0)
        pynvml.nvmlShutdown()


def detect_nvfp4_backend():
    for bk in ["trtllm", "cutlass"]:
        try:
            with torch.cuda.device(0):
                dev = torch.device("cuda:0")
                gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
                A_q, A_sf = flashinfer.fp4_quantize(torch.randn((256, 8192), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                B_q, B_sf = flashinfer.fp4_quantize(torch.randn((8192, 8192), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                C = torch.empty((256, 8192), dtype=torch.bfloat16, device=dev)
                flashinfer.mm_fp4(A_q, B_q.t(), A_sf, B_sf.t(), alpha=gs, out_dtype=torch.bfloat16, out=C, backend=bk, use_nvfp4=True)
                torch.cuda.synchronize(0)
            return bk
        except Exception:
            pass
    raise RuntimeError("No NVFP4 backend")


def build_gemm_graph(prec, M, streams, nvfp4_bk):
    if prec == "BF16":
        R = 4
    elif prec == "FP8":
        R = 8
    else:
        R = 14
    mult = max(1, 28 // R) if M <= 256 else max(1, 8 // R)
    g_steps = R * mult
    data, cgs = [], []
    bpg = 0
    for g in range(NGPU):
        with torch.cuda.device(g):
            dev = torch.device(f"cuda:{g}")
            if prec == "BF16":
                A = torch.randn((M, K_DIM), dtype=torch.bfloat16, device=dev) * 0.02
                Bs = [torch.randn((K_DIM, N_DIM), dtype=torch.bfloat16, device=dev) * 0.02 for _ in range(R)]
                C = torch.empty((M, N_DIM), dtype=torch.bfloat16, device=dev)
                item = (A, Bs, C, None, None, None)
                bpg = (M * K_DIM + K_DIM * N_DIM + M * N_DIM) * 2
            elif prec == "FP8":
                A = (torch.randn((M, K_DIM), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn)
                Bs = [(torch.randn((N_DIM, K_DIM), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn).t() for _ in range(R)]
                sa = torch.tensor(1.0, dtype=torch.float32, device=dev)
                sb = torch.tensor(1.0, dtype=torch.float32, device=dev)
                C = torch.empty((M, N_DIM), dtype=torch.bfloat16, device=dev)
                item = (A, Bs, C, sa, sb, None)
                bpg = M * K_DIM + K_DIM * N_DIM + M * N_DIM * 2
            else:
                gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
                A_q, A_sf = flashinfer.fp4_quantize(torch.randn((M, K_DIM), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                Bs, B_sfs = [], []
                for _ in range(R):
                    bq, bsf = flashinfer.fp4_quantize(torch.randn((N_DIM, K_DIM), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                    Bs.append(bq); B_sfs.append(bsf)
                C = torch.empty((M, N_DIM), dtype=torch.bfloat16, device=dev)
                item = (A_q, Bs, C, A_sf, B_sfs, gs)
                bpg = (A_q.numel()*A_q.element_size() + A_sf.numel()*A_sf.element_size() +
                       Bs[0].numel()*Bs[0].element_size() + B_sfs[0].numel()*B_sfs[0].element_size() +
                       C.numel()*C.element_size())
            data.append(item)
            s = streams[g]
            def _run(it, idx):
                A_, Bs_, C_, s1_, s2_, al_ = it
                if prec == "BF16": torch.matmul(A_, Bs_[idx], out=C_)
                elif prec == "FP8": torch._scaled_mm(A_, Bs_[idx], scale_a=s1_, scale_b=s2_, out_dtype=torch.bfloat16, out=C_)
                else: flashinfer.mm_fp4(A_, Bs_[idx].t(), s1_, s2_[idx].t(), alpha=al_, out_dtype=torch.bfloat16, out=C_, backend=nvfp4_bk, use_nvfp4=True)
            with torch.cuda.stream(s):
                for w in range(R + 4): _run(item, w % R)
            s.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s):
                for k in range(g_steps): _run(item, k % R)
            s.synchronize()
            cgs.append(cg)
    # Measure single replay ms on GPU 0
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.device(0), torch.cuda.stream(streams[0]):
        ev0.record(streams[0])
        for _ in range(4): cgs[0].replay()
        ev1.record(streams[0])
    ev1.synchronize()
    ms_rep = ev0.elapsed_time(ev1) / 4.0
    return {"prec": prec, "M": M, "R": R, "g_steps": g_steps, "bpg": bpg, "ms_rep": ms_rep, "data": data, "cgs": cgs}


def main():
    lib = load_lib()
    # Pin main launcher thread strictly to idle Socket 1 CPU 72
    pin_rc = lib.pin_current_thread_cpu(72)
    print(f"[P2] Main launcher pinned to Socket-1 CPU 72 (rc={pin_rc})", flush=True)

    nvfp4_bk = detect_nvfp4_backend()
    nvml = NvmlRecorder(lib, NGPU, interval_s=0.01)
    nvml.start()

    csv_path = os.path.join(OUT_DIR, "p2_nvml_timeseries.csv")
    csv_f = open(csv_path, "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["phase", "condition", "seed", "rel_t_ms", "gpu_id", "sm_clock_mhz", "mem_clock_mhz", "power_mw", "temp_c", "throttle_reasons"])

    # =========================================================================
    # PILLAR 2A: CE-Only NV18 Power-Tax Calibration (6 modes x 2.0s x 5 seeds)
    # =========================================================================
    ce_only_modes = [
        ("CE_0pct",     0),
        ("CE_25pct",    3),
        ("CE_50pct",    2),
        ("CE_100pct",   1),
        ("CE_UNIDIR_A", 4),
        ("CE_UNIDIR_B", 5),
    ]
    p2a_trials = []
    print("=== Pillar 2A: CE-Only NV18 Power-Tax Calibration (6 modes x 5 seeds) ===", flush=True)
    for seed in SEEDS:
        ord_m = list(ce_only_modes)
        random.Random(2100 + seed).shuffle(ord_m)
        for mname, lm in ord_m:
            if lm > 0:
                lib.ce_set_pace_sleep_us(0)
                lib.ce_start(lm, 0)
            t_start = nvml.now_ms()
            time.sleep(1.2) # ramp discard
            t_ss0 = nvml.now_ms()
            wt0 = time.perf_counter()
            if lm > 0:
                lib.ce_begin_window()
            time.sleep(0.8) # steady-state 0.8s
            win_s = time.perf_counter() - wt0
            tx_arr, rx_arr = [0.0]*4, [0.0]*4
            if lm > 0:
                tx_c, rx_c = (ctypes.c_double*4)(), (ctypes.c_double*4)()
                lib.ce_end_window_dir(win_s, tx_c, rx_c)
                tx_arr = [float(tx_c[g]) for g in range(4)]
                rx_arr = [float(rx_c[g]) for g in range(4)]
                lib.ce_stop(0)
            t_ss1 = nvml.now_ms()
            nstats, _ = nvml.summarize(t_ss0, t_ss1)
            _, all_rows = nvml.summarize(t_start, t_ss1)
            for r in all_rows:
                csv_w.writerow(["p2a_ce_only", mname, seed, f"{r[0]-t_start:.1f}", r[1], r[2], r[3], r[4], r[5], hex(r[6])])
            nvml.clear()
            per_gpu = []
            for g in range(4):
                per_gpu.append({
                    "g": g, "tx_gbs": tx_arr[g], "rx_gbs": rx_arr[g],
                    "sm_clk": nstats[g]["sm_clk"], "sustained_mean_power_w": nstats[g]["sustained_mean_power_w"],
                    "peak_10ms_power_w": nstats[g]["peak_10ms_power_w"], "temp_c": nstats[g]["temp_c"],
                })
            p2a_trials.append({"mode": mname, "seed": seed, "per_gpu": per_gpu})

    # =========================================================================
    # PILLAR 2B & 2C: Build Cold-L2 GEMM Graphs for {BF16, FP8, NVFP4} x M={256, 1024, 4096}
    # =========================================================================
    streams = [torch.cuda.Stream(device=g) for g in range(NGPU)]
    graphs = {}
    print("=== Pillar 2B/2C: Building Cold-L2 GEMM Graphs ===", flush=True)
    for prec in ["BF16", "FP8", "NVFP4"]:
        for M in [256, 1024, 4096]:
            graphs[(prec, M)] = build_gemm_graph(prec, M, streams, nvfp4_bk)
            print(f"  Built {prec:5s} M={M:4d}: ms/rep={graphs[(prec,M)]['ms_rep']:.3f}", flush=True)

    # 16 primary (>=6.5s) + 6 cool sub-TDP (>=3.5s) + 2 Module 2900W CPU72 (>=6.5s) = 24 conditions
    # Format: (cond_name, prec, M, ce_label, lib_mode, dur_s, ramp_s, cool_s, cpu72)
    p2bc_conds = [
        # 16 Primary >=6.5s (final 5.0s steady state)
        ("FP8_M4096_iso",         "FP8",   4096, "CE_0pct",   0, 6.5, 1.5, 2.0, False),
        ("FP8_M4096_ce25",        "FP8",   4096, "CE_25pct",  3, 6.5, 1.5, 2.0, False),
        ("FP8_M4096_ce50",        "FP8",   4096, "CE_50pct",  2, 6.5, 1.5, 2.0, False),
        ("FP8_M4096_ce100",       "FP8",   4096, "CE_100pct", 1, 6.5, 1.5, 2.0, False),
        ("BF16_M4096_iso",        "BF16",  4096, "CE_0pct",   0, 6.5, 1.5, 2.0, False),
        ("BF16_M4096_ce100",      "BF16",  4096, "CE_100pct", 1, 6.5, 1.5, 2.0, False),
        ("NVFP4_M4096_iso",       "NVFP4", 4096, "CE_0pct",   0, 6.5, 1.5, 2.0, False),
        ("NVFP4_M4096_ce50",      "NVFP4", 4096, "CE_50pct",  2, 6.5, 1.5, 2.0, False),
        ("NVFP4_M4096_ce100",     "NVFP4", 4096, "CE_100pct", 1, 6.5, 1.5, 2.0, False),
        ("FP8_M1024_iso",         "FP8",   1024, "CE_0pct",   0, 6.5, 1.5, 0.5, False),
        ("FP8_M1024_ce50",        "FP8",   1024, "CE_50pct",  2, 6.5, 1.5, 0.5, False),
        ("FP8_M1024_ce100",       "FP8",   1024, "CE_100pct", 1, 6.5, 1.5, 0.5, False),
        ("FP8_M256_iso",          "FP8",    256, "CE_0pct",   0, 6.5, 1.5, 0.5, False),
        ("FP8_M256_ce100",        "FP8",    256, "CE_100pct", 1, 6.5, 1.5, 0.5, False),
        ("BF16_M256_iso",         "BF16",   256, "CE_0pct",   0, 6.5, 1.5, 0.5, False),
        ("BF16_M256_ce100",       "BF16",   256, "CE_100pct", 1, 6.5, 1.5, 0.5, False),
        # 6 Cool sub-TDP >=3.5s (final 2.0s steady state)
        ("BF16_M1024_iso",        "BF16",  1024, "CE_0pct",   0, 3.5, 1.5, 0.5, False),
        ("BF16_M1024_ce100",      "BF16",  1024, "CE_100pct", 1, 3.5, 1.5, 0.5, False),
        ("NVFP4_M1024_iso",       "NVFP4", 1024, "CE_0pct",   0, 3.5, 1.5, 0.5, False),
        ("NVFP4_M1024_ce100",     "NVFP4", 1024, "CE_100pct", 1, 3.5, 1.5, 0.5, False),
        ("NVFP4_M256_iso",        "NVFP4",  256, "CE_0pct",   0, 3.5, 1.5, 0.5, False),
        ("NVFP4_M256_ce100",      "NVFP4",  256, "CE_100pct", 1, 3.5, 1.5, 0.5, False),
        # 2 Pillar 2C Module 2900W Grace Socket-0 CPU72 burn conditions (>=6.5s, 2.0s cooldown)
        ("FP8_M4096_iso_CPU72",   "FP8",   4096, "CE_0pct",   0, 6.5, 1.5, 2.0, True),
        ("FP8_M4096_ce100_CPU72", "FP8",   4096, "CE_100pct", 1, 6.5, 1.5, 2.0, True),
    ]

    p2bc_trials = []
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]

    for seed in SEEDS:
        print(f"=== Pillar 2B/2C Seed {seed} ({len(p2bc_conds)} conditions) ===", flush=True)
        ord_c = list(p2bc_conds)
        random.Random(2200 + seed).shuffle(ord_c)
        for cname, prec, M, ce_lbl, lm, dur_s, ramp_s, cool_s, cpu72 in ord_c:
            gi = graphs[(prec, M)]
            cgs = gi["cgs"]
            # Batch size of graph replays per chunk (~50 ms chunk so we hit exact ramp_s and dur_s!)
            chunk_reps = max(1, int(round(50.0 / max(gi["ms_rep"], 0.1))))
            ss_dur_s = dur_s - ramp_s

            if cpu72:
                lib.cpu_burn_start(72, 0) # 72 pthreads strictly on Socket 0 CPUs 0..71
                time.sleep(0.2)
            if lm > 0:
                lib.ce_set_pace_sleep_us(0)
                lib.ce_start(lm, 160)

            t_trial_start = nvml.now_ms()
            wall0 = time.perf_counter()

            # Phase 1: Ramp (discard first ramp_s = 1.5s)
            while (time.perf_counter() - wall0) < ramp_s:
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                        for _ in range(chunk_reps): cgs[g].replay()
                for g in range(NGPU):
                    streams[g].synchronize()

            # Phase 2: Steady-State Measurement Window (final 5.0s or 2.0s)
            t_ss0 = nvml.now_ms()
            ss_wall0 = time.perf_counter()
            if lm > 0:
                lib.ce_begin_window()

            # Track exact GPU event time & replay count per GPU during steady-state
            ss_gpu_ms = [0.0] * NGPU
            ss_replays = 0
            while (time.perf_counter() - ss_wall0) < ss_dur_s:
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                        ev0[g].record(streams[g])
                        for _ in range(chunk_reps): cgs[g].replay()
                        ev1[g].record(streams[g])
                for g in range(NGPU):
                    ev1[g].synchronize()
                    ss_gpu_ms[g] += float(ev0[g].elapsed_time(ev1[g]))
                ss_replays += chunk_reps

            ss_win_s = time.perf_counter() - ss_wall0
            t_ss1 = nvml.now_ms()
            tx_arr, rx_arr = [0.0]*4, [0.0]*4
            if lm > 0:
                tx_c, rx_c = (ctypes.c_double*4)(), (ctypes.c_double*4)()
                lib.ce_end_window_dir(ss_win_s, tx_c, rx_c)
                tx_arr = [float(tx_c[g]) for g in range(4)]
                rx_arr = [float(rx_c[g]) for g in range(4)]
                lib.ce_stop(160)
            if cpu72:
                lib.cpu_burn_stop()

            nstats, _ = nvml.summarize(t_ss0, t_ss1)
            _, all_rows = nvml.summarize(t_trial_start, t_ss1)
            phase_tag = "p2c_module2900w" if cpu72 else ("p2b_primary" if dur_s >= 6.0 else "p2b_cool")
            for r in all_rows:
                csv_w.writerow([phase_tag, cname, seed, f"{r[0]-t_trial_start:.1f}", r[1], r[2], r[3], r[4], r[5], hex(r[6])])
            nvml.clear()

            tot_gemms = ss_replays * gi["g_steps"]
            per_gpu = []
            for g in range(NGPU):
                ms_per_gemm = ss_gpu_ms[g] / max(tot_gemms, 1)
                tflops = (2.0 * M * N_DIM * K_DIM * tot_gemms) / (ss_gpu_ms[g] * 1e-3) / 1e12
                per_gpu.append({
                    "g": g, "ms_per_gemm": ms_per_gemm, "ss_gpu_ms": ss_gpu_ms[g], "tflops": tflops,
                    "tx_gbs": tx_arr[g], "rx_gbs": rx_arr[g],
                    "sm_clk": nstats[g]["sm_clk"], "median_sm_clk": nstats[g]["median_sm_clk"],
                    "sustained_mean_power_w": nstats[g]["sustained_mean_power_w"],
                    "peak_10ms_power_w": nstats[g]["peak_10ms_power_w"],
                    "temp_c": nstats[g]["temp_c"], "temp_start_c": nstats[g]["temp_start_c"],
                    "throttle_frac": nstats[g]["throttle_frac"], "sw_power_cap_frac": nstats[g]["sw_power_cap_frac"],
                    "nvml_n": nstats[g]["n"],
                })
            p2bc_trials.append({
                "condition": cname, "prec": prec, "M": M, "ce_label": ce_lbl, "cpu72": cpu72,
                "dur_s": dur_s, "ramp_s": ramp_s, "ss_win_s": ss_win_s, "seed": seed, "per_gpu": per_gpu,
            })
            # Enforce exact cooldown discipline
            time.sleep(cool_s)
        csv_f.flush()

    csv_f.close()
    nvml.stop()
    lib.ce_destroy()

    # =========================================================================
    # Analytics: Power-Tax Slope, Clock-Ratio Law Fit, M=256 Masking, & 2900W Coupling
    # =========================================================================
    # 2A CE-only power-tax regression
    p2a_by_ms = {(t["mode"], t["seed"]): t for t in p2a_trials}
    ce_only_summary = {}
    idle_pts_bw, idle_pts_dp = [], []
    tx_only_dp, rx_only_dp = [], []
    for m in ["CE_0pct", "CE_25pct", "CE_50pct", "CE_100pct", "CE_UNIDIR_A", "CE_UNIDIR_B"]:
        pw_s, tx_s, rx_s = [], [], []
        for s in SEEDS:
            tr = p2a_by_ms[(m, s)]
            pw_s.append(float(np.mean([g["sustained_mean_power_w"] for g in tr["per_gpu"]])))
            tx_s.append(float(np.mean([g["tx_gbs"] for g in tr["per_gpu"]])))
            rx_s.append(float(np.mean([g["rx_gbs"] for g in tr["per_gpu"]])))
        ce_only_summary[m] = {"median_power_w": float(np.median(pw_s)), "mean_tx_gbs": float(np.mean(tx_s)), "mean_rx_gbs": float(np.mean(rx_s))}
    p_idle0 = ce_only_summary["CE_0pct"]["median_power_w"]
    for m in ["CE_0pct", "CE_25pct", "CE_50pct", "CE_100pct"]:
        bw_tbps = (ce_only_summary[m]["mean_tx_gbs"] + ce_only_summary[m]["mean_rx_gbs"]) / 1000.0
        idle_pts_bw.append(bw_tbps)
        idle_pts_dp.append(ce_only_summary[m]["median_power_w"] - p_idle0)
    # Pure TX vs RX idle power delta from UNIDIR_A + UNIDIR_B
    for s in SEEDS:
        p0_g = [p2a_by_ms[("CE_0pct", s)]["per_gpu"][g]["sustained_mean_power_w"] for g in range(4)]
        trA, trB = p2a_by_ms[("CE_UNIDIR_A", s)], p2a_by_ms[("CE_UNIDIR_B", s)]
        for g in range(4):
            t_tr = trA if g in (0, 2) else trB
            r_tr = trA if g in (1, 3) else trB
            tx_only_dp.append((t_tr["per_gpu"][g]["sustained_mean_power_w"] - p0_g[g]) / max(t_tr["per_gpu"][g]["tx_gbs"]/1000.0, 1e-3))
            rx_only_dp.append((r_tr["per_gpu"][g]["sustained_mean_power_w"] - p0_g[g]) / max(r_tr["per_gpu"][g]["rx_gbs"]/1000.0, 1e-3))
    idle_slope_w_per_tbps = float(np.dot(idle_pts_bw, idle_pts_dp) / max(np.dot(idle_pts_bw, idle_pts_bw), 1e-9))

    # Summarize 2B/2C per condition
    by_cs = {(t["condition"], t["seed"]): t for t in p2bc_trials}
    cond_summary = {}
    for cname, prec, M, ce_lbl, lm, dur_s, ramp_s, cool_s, cpu72 in p2bc_conds:
        iso_name = f"{prec}_M{M}_iso"
        sw_l, sc_l, dr_l, pw_l, pk_l, clk_l, bw_l = [], [], [], [], [], [], []
        for s in SEEDS:
            tr = by_cs[(cname, s)]
            iso = by_cs[(iso_name, s)]
            sw_g = [100.0 * (tr["per_gpu"][g]["ms_per_gemm"] / iso["per_gpu"][g]["ms_per_gemm"] - 1.0) for g in range(4)]
            sc_g = [100.0 * ((tr["per_gpu"][g]["ms_per_gemm"] * max(tr["per_gpu"][g]["sm_clk"], 1.0)) /
                             (iso["per_gpu"][g]["ms_per_gemm"] * max(iso["per_gpu"][g]["sm_clk"], 1.0)) - 1.0) for g in range(4)]
            dr_g = [100.0 * (1.0 - tr["per_gpu"][g]["sm_clk"] / max(iso["per_gpu"][g]["sm_clk"], 1.0)) for g in range(4)]
            sw_l.append(float(np.mean(sw_g))); sc_l.append(float(np.mean(sc_g))); dr_l.append(float(np.mean(dr_g)))
            pw_l.append(float(np.mean([g["sustained_mean_power_w"] for g in tr["per_gpu"]])))
            pk_l.append(float(np.max([g["peak_10ms_power_w"] for g in tr["per_gpu"]])))
            clk_l.append(float(np.mean([g["sm_clk"] for g in tr["per_gpu"]])))
            bw_l.append(float(np.mean([g["tx_gbs"] + g["rx_gbs"] for g in tr["per_gpu"]])))
        cond_summary[cname] = {
            "per_seed_wall_pct": sw_l, "per_seed_cycle_pct": sc_l, "per_seed_clock_droop_pct": dr_l,
            "median_wall_pct": float(np.median(sw_l)), "median_cycle_pct": float(np.median(sc_l)),
            "median_clock_droop_pct": float(np.median(dr_l)),
            "iqr_clock_droop_pct": float(np.percentile(dr_l, 75) - np.percentile(dr_l, 25)),
            "median_sm_clk_mhz": float(np.median(clk_l)),
            "sustained_mean_power_w": float(np.median(pw_l)),
            "peak_10ms_power_w": float(np.max(pk_l)),
            "mean_bidir_gbs": float(np.mean(bw_l)),
        }

    # Active-compute unclamped power-tax slope from FP8 M=1024 + NVFP4 M=1024; primary NV18 power tax from pure CE-only 2A
    fp8_1024_p0 = cond_summary["FP8_M1024_iso"]["sustained_mean_power_w"]
    act_bw, act_dp = [], []
    for cn in ["FP8_M1024_iso", "FP8_M1024_ce50", "FP8_M1024_ce100"]:
        act_bw.append(cond_summary[cn]["mean_bidir_gbs"] / 1000.0)
        act_dp.append(cond_summary[cn]["sustained_mean_power_w"] - fp8_1024_p0)
    active_slope_w_per_tbps = float(np.dot(act_bw, act_dp) / max(np.dot(act_bw, act_bw), 1e-9))
    # Pure NV18 power-tax slope (free of compute stall-relief confound!) comes from Pillar 2A CE-only regression
    p2_nv18_power_tax_w_per_tbps = idle_slope_w_per_tbps

    # Fit TDP-clamped clock-ratio law: f_ovl/f_iso = (P_cap / (P_iso_eff + dP_nv18))^(1/alpha) across M=4096 points
    # where P_iso_eff accounts for stall-relieved compute power on high-TDP clamped kernels
    P_cap = 1400.0
    m4096_pts = []
    for cn in ["FP8_M4096_iso", "FP8_M4096_ce25", "FP8_M4096_ce50", "FP8_M4096_ce100",
               "BF16_M4096_iso", "BF16_M4096_ce100", "NVFP4_M4096_iso", "NVFP4_M4096_ce50", "NVFP4_M4096_ce100"]:
        prec = cn.split("_")[0]
        p_iso = cond_summary[f"{prec}_M4096_iso"]["sustained_mean_power_w"]
        f_iso = cond_summary[f"{prec}_M4096_iso"]["median_sm_clk_mhz"]
        f_obs = cond_summary[cn]["median_sm_clk_mhz"]
        bw_tbps = cond_summary[cn]["mean_bidir_gbs"] / 1000.0
        sc_frac = max(0.0, cond_summary[cn]["median_cycle_pct"] / 100.0)
        m4096_pts.append((cn, p_iso, f_iso, f_obs / max(f_iso, 1.0), bw_tbps, sc_frac))

    best_r2, best_alpha, best_tax_eff = -1e9, 1.5, p2_nv18_power_tax_w_per_tbps
    obs_y = np.array([p[3] for p in m4096_pts])
    for tax_eff in np.linspace(max(20.0, 0.5 * p2_nv18_power_tax_w_per_tbps), max(250.0, 2.5 * p2_nv18_power_tax_w_per_tbps), 47):
        for alpha in np.linspace(0.8, 3.5, 55):
            preds = []
            for cn, p_iso, f_iso, _, bw_tbps, sc_frac in m4096_pts:
                # If already TDP-clamped in iso (f_iso < 2000), P_iso is at cap so effective demand scales with NV18 tax
                p_base = P_cap if f_iso < 2000.0 else p_iso
                p_req = p_base + tax_eff * bw_tbps
                if p_req > P_cap:
                    fr = (P_cap / p_req) ** (1.0 / alpha)
                else:
                    fr = 1.0
                preds.append(fr)
            preds = np.array(preds)
            ss_res = float(np.sum((obs_y - preds) ** 2))
            ss_tot = float(np.sum((obs_y - np.mean(obs_y)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            if r2 > best_r2:
                best_r2, best_alpha, best_tax_eff = r2, float(alpha), float(tax_eff)

    # Sustained M=256 DVFS masking boost (positive = SM clock RISES under CE!)
    bf16_m256_boost_per_seed = [-x for x in cond_summary["BF16_M256_ce100"]["per_seed_clock_droop_pct"]]
    fp8_m256_boost_per_seed = [-x for x in cond_summary["FP8_M256_ce100"]["per_seed_clock_droop_pct"]]
    m256_boost_bf16 = float(np.median(bf16_m256_boost_per_seed))
    m256_boost_fp8 = float(np.median(fp8_m256_boost_per_seed))
    p2_m256_steady_boost = max(m256_boost_bf16, m256_boost_fp8)

    # Pillar 2C: 2900 W Grace Socket-0 CPU72 Coupling (GPU0+GPU1 vs simultaneous idle-Socket-1 GPU2+GPU3!)
    mod_stats = {}
    for base_c, cpu_c in [("FP8_M4096_iso", "FP8_M4096_iso_CPU72"), ("FP8_M4096_ce100", "FP8_M4096_ce100_CPU72")]:
        diff_droop_l, s0_droop_l, s1_droop_l, s0_pw_l, s1_pw_l, s0_tfl_l, s1_tfl_l = [], [], [], [], [], [], []
        for s in SEEDS:
            btr = by_cs[(base_c, s)]
            ctr = by_cs[(cpu_c, s)]
            d_s0 = np.mean([100.0 * (1.0 - ctr["per_gpu"][g]["sm_clk"] / max(btr["per_gpu"][g]["sm_clk"], 1.0)) for g in (0, 1)])
            d_s1 = np.mean([100.0 * (1.0 - ctr["per_gpu"][g]["sm_clk"] / max(btr["per_gpu"][g]["sm_clk"], 1.0)) for g in (2, 3)])
            p_s0 = np.mean([ctr["per_gpu"][g]["sustained_mean_power_w"] for g in (0, 1)])
            p_s1 = np.mean([ctr["per_gpu"][g]["sustained_mean_power_w"] for g in (2, 3)])
            t_s0 = np.mean([100.0 * (ctr["per_gpu"][g]["ms_per_gemm"] / btr["per_gpu"][g]["ms_per_gemm"] - 1.0) for g in (0, 1)])
            t_s1 = np.mean([100.0 * (ctr["per_gpu"][g]["ms_per_gemm"] / btr["per_gpu"][g]["ms_per_gemm"] - 1.0) for g in (2, 3)])
            s0_droop_l.append(float(d_s0)); s1_droop_l.append(float(d_s1))
            diff_droop_l.append(float(d_s0 - d_s1))
            s0_pw_l.append(float(p_s0)); s1_pw_l.append(float(p_s1))
            s0_tfl_l.append(float(t_s0)); s1_tfl_l.append(float(t_s1))
        mod_stats[cpu_c] = {
            "per_seed_diff_droop_pct": diff_droop_l,
            "median_diff_droop_pct": float(np.median(diff_droop_l)),
            "iqr_diff_droop_pct": float(np.percentile(diff_droop_l, 75) - np.percentile(diff_droop_l, 25)),
            "median_sock0_gpu01_droop_pct": float(np.median(s0_droop_l)),
            "median_sock1_gpu23_droop_pct": float(np.median(s1_droop_l)),
            "median_sock0_gpu01_power_w": float(np.median(s0_pw_l)),
            "median_sock1_gpu23_power_w": float(np.median(s1_pw_l)),
            "median_sock0_gpu01_wall_slowdown_pct": float(np.median(s0_tfl_l)),
            "median_sock1_gpu23_wall_slowdown_pct": float(np.median(s1_tfl_l)),
        }

    out = {
        "p2a_ce_only_summary": ce_only_summary,
        "p2a_idle_power_tax_w_per_tbps": idle_slope_w_per_tbps,
        "p2a_idle_tx_w_per_tbps": float(np.median(tx_only_dp)),
        "p2a_idle_rx_w_per_tbps": float(np.median(rx_only_dp)),
        "p2b_active_unclamped_power_tax_w_per_tbps": active_slope_w_per_tbps,
        "p2_nv18_power_tax_w_per_tbps": p2_nv18_power_tax_w_per_tbps,
        "p2_clock_law_fit": {"alpha": best_alpha, "r2": best_r2, "p_cap_w": P_cap},
        "p2_m256_steady_dvfs_masking": {
            "bf16_m256_boost_pct": m256_boost_bf16,
            "fp8_m256_boost_pct": m256_boost_fp8,
            "max_boost_pct": p2_m256_steady_boost,
            "bf16_per_seed": bf16_m256_boost_per_seed,
            "fp8_per_seed": fp8_m256_boost_per_seed,
        },
        "p2c_module_2900w_coupling": mod_stats,
        "p2bc_condition_summary": cond_summary,
        "p2a_raw_trials": p2a_trials,
        "p2bc_raw_trials": p2bc_trials,
    }
    with open(os.path.join(OUT_DIR, "p2_dvfs_power_and_module2900w.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== PILLAR 2 KEY HIGHLIGHTS ===", flush=True)
    print(f"  2A Idle Power Tax: {idle_slope_w_per_tbps:.1f} W/TBps (TX={np.median(tx_only_dp):.1f}, RX={np.median(rx_only_dp):.1f}) | 2B Active FP8 M=1024 Tax: {active_slope_w_per_tbps:.1f} W/TBps", flush=True)
    print(f"  2B Clock Law Fit: alpha={best_alpha:.2f}, R^2={best_r2:.4f}", flush=True)
    print(f"  2B M=256 Steady 5s DVFS Masking Boost: BF16={m256_boost_bf16:+.2f}%, FP8={m256_boost_fp8:+.2f}%", flush=True)
    for k, v in mod_stats.items():
        print(f"  2C {k}: Sock0_GPU01 droop={v['median_sock0_gpu01_droop_pct']:+.2f}% ({v['median_sock0_gpu01_power_w']:.1f}W) vs Sock1_GPU23 droop={v['median_sock1_gpu23_droop_pct']:+.2f}% ({v['median_sock1_gpu23_power_w']:.1f}W) -> diff={v['median_diff_droop_pct']:+.2f}%", flush=True)


if __name__ == "__main__":
    main()
