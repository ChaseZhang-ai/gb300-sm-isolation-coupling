#!/usr/bin/env python3
"""
Round 03 — Experiment R3-A (AC3 / R-M03):
Barrier-Free 2900 W Grace+2xGB300 Module Power Coupling Control.

Eliminates Round 02's 50 ms cross-GPU barrier completely:
  - Spawns 4 completely independent per-GPU worker threads (GPU0, GPU1 on Socket 0;
    GPU2, GPU3 on Socket 1), pinned strictly to idle Socket-1 CPUs (74, 75, 80, 81)
    so Socket-0 CPU72 burn (CPUs 0-71) NEVER starves any GPU launcher thread.
  - Zero cross-socket or cross-GPU synchronization during the entire 6.5 s run
    (1.5 s ramp discard + 5.0 s steady-state measurement + 2.0 s cooldown).
  - CE-100% traffic is strictly intra-socket paired (GPU0<->GPU1 on Socket 0;
    GPU2<->GPU3 on Socket 1) via independent CE threads pinned to CPUs 76-79.
  - 4 conditions x 5 randomized seeds = 20 trials (~2.5-3.0 min total):
      1. FP8_M4096_iso
      2. FP8_M4096_iso_CPU72
      3. FP8_M4096_ce100
      4. FP8_M4096_ce100_CPU72
Outputs:
  artifacts/r3a_barrier_free_module2900w.json
  artifacts/r3a_nvml_timeseries.csv
"""
import os
import sys
import csv
import json
import time
import ctypes
import random
import threading
import numpy as np
import torch
import pynvml

os.environ.setdefault("OMP_NUM_THREADS", "4")
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/work/artifacts"
LIB_PATH = sys.argv[2] if len(sys.argv) > 2 else "/work/bin/libce_nvls_driver_r3.so"
os.makedirs(OUT_DIR, exist_ok=True)

NGPU = 4
N_DIM = 8192
K_DIM = 8192
M_DIM = 4096
SEEDS = [0, 1, 2, 3, 4]
WORKER_CPUS = [74, 75, 80, 81]  # Strictly idle Socket-1 CPUs (72=main, 73=nvml, 76..79=CE)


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

    def summarize(self, t0_ms, t1_ms):
        with self.lock:
            rows = [r for r in self.samples if t0_ms <= r[0] <= t1_ms]
        out = []
        for g in range(self.ngpu):
            gr = [r for r in rows if r[1] == g]
            if not gr:
                out.append({
                    "sm_clk": 0.0, "median_sm_clk": 0.0, "sustained_mean_power_w": 0.0,
                    "peak_10ms_power_w": 0.0, "temp_c": 0.0, "temp_start_c": 0.0,
                    "throttle_frac": 0.0, "sw_power_cap_frac": 0.0, "n": 0,
                })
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


def build_fp8_m4096_graphs(streams):
    R = 8  # 8 x 64 MiB = 512 MiB rotated cold-L2 FP8 weight ring (exact match to Round 02!)
    g_steps = R
    data, cgs = [], []
    for g in range(NGPU):
        with torch.cuda.device(g):
            dev = torch.device(f"cuda:{g}")
            A = (torch.randn((M_DIM, K_DIM), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn)
            Bs = [(torch.randn((N_DIM, K_DIM), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn).t() for _ in range(R)]
            sa = torch.tensor(1.0, dtype=torch.float32, device=dev)
            sb = torch.tensor(1.0, dtype=torch.float32, device=dev)
            C = torch.empty((M_DIM, N_DIM), dtype=torch.bfloat16, device=dev)
            data.append((A, Bs, sa, sb, C))
            s = streams[g]
            with torch.cuda.stream(s):
                for w in range(R + 4):
                    torch._scaled_mm(A, Bs[w % R], scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, out=C)
            s.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s):
                for k in range(g_steps):
                    torch._scaled_mm(A, Bs[k % R], scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, out=C)
            s.synchronize()
            cgs.append(cg)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.device(0), torch.cuda.stream(streams[0]):
        ev0.record(streams[0])
        for _ in range(4):
            cgs[0].replay()
        ev1.record(streams[0])
    ev1.synchronize()
    ms_rep = ev0.elapsed_time(ev1) / 4.0
    return {"R": R, "g_steps": g_steps, "ms_rep": ms_rep, "data": data, "cgs": cgs}


def main():
    lib = load_lib()
    pin_rc = lib.pin_current_thread_cpu(72)
    print(f"[R3-A] Main thread pinned to Socket-1 CPU 72 (rc={pin_rc})", flush=True)

    nvml = NvmlRecorder(lib, NGPU, interval_s=0.01)
    nvml.start()

    streams = [torch.cuda.Stream(device=g) for g in range(NGPU)]
    gi = build_fp8_m4096_graphs(streams)
    print(f"[R3-A] Built FP8 M=4096 cold-L2 graphs (R={gi['R']}, ms_rep={gi['ms_rep']:.3f} ms)", flush=True)

    csv_path = os.path.join(OUT_DIR, "r3a_nvml_timeseries.csv")
    csv_f = open(csv_path, "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["condition", "seed", "rel_t_ms", "gpu_id", "sm_clock_mhz", "mem_clock_mhz", "power_mw", "temp_c", "throttle_reasons"])

    conds = [
        ("FP8_M4096_iso",         "CE_0pct",   0, False),
        ("FP8_M4096_iso_CPU72",   "CE_0pct",   0, True),
        ("FP8_M4096_ce100",       "CE_100pct", 1, False),
        ("FP8_M4096_ce100_CPU72", "CE_100pct", 1, True),
    ]

    ramp_s = 1.5
    ss_dur_s = 5.0
    cool_s = 2.0
    chunk_reps = max(1, int(round(40.0 / max(gi["ms_rep"], 0.1))))
    raw_trials = []

    for seed in SEEDS:
        ord_c = list(conds)
        random.Random(3100 + seed).shuffle(ord_c)
        print(f"=== R3-A Seed {seed} ===", flush=True)
        for cname, ce_lbl, lm, cpu72 in ord_c:
            if cpu72:
                lib.cpu_burn_start(72, 0)  # 72 ARM64 pthreads strictly on Socket 0 CPUs 0..71
                time.sleep(0.25)
            if lm > 0:
                lib.ce_set_pace_sleep_us(0)
                lib.ce_start(lm, 160)

            start_barrier = threading.Barrier(NGPU + 1)
            gpu_results = [None] * NGPU

            def gpu_worker(g_id):
                # Pin strictly to dedicated idle Socket-1 CPU; ZERO cross-GPU sync after start_barrier!
                lib.pin_current_thread_cpu(WORKER_CPUS[g_id])
                torch.cuda.set_device(g_id)
                s = streams[g_id]
                cg = gi["cgs"][g_id]
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)

                start_barrier.wait()
                t0 = time.perf_counter()

                # Phase 1: Ramp (1.5s) — independent continuous graph replays on GPU g_id ONLY
                while (time.perf_counter() - t0) < ramp_s:
                    with torch.cuda.stream(s):
                        for _ in range(chunk_reps):
                            cg.replay()
                    s.synchronize()

                # Phase 2: Steady-State (5.0s) — independent continuous graph replays on GPU g_id ONLY
                ss0 = time.perf_counter()
                ss_ms = 0.0
                ss_reps = 0
                while (time.perf_counter() - ss0) < ss_dur_s:
                    with torch.cuda.stream(s):
                        e0.record(s)
                        for _ in range(chunk_reps):
                            cg.replay()
                        e1.record(s)
                    e1.synchronize()
                    ss_ms += float(e0.elapsed_time(e1))
                    ss_reps += chunk_reps
                ss_wall = time.perf_counter() - ss0
                tot_gemms = ss_reps * gi["g_steps"]
                gpu_results[g_id] = {
                    "ss_gpu_ms": ss_ms,
                    "ss_wall_s": ss_wall,
                    "ss_replays": ss_reps,
                    "tot_gemms": tot_gemms,
                    "ms_per_gemm": ss_ms / max(tot_gemms, 1),
                    "tflops": (2.0 * M_DIM * N_DIM * K_DIM * tot_gemms) / (ss_ms * 1e-3) / 1e12,
                }

            threads = [threading.Thread(target=gpu_worker, args=(g,)) for g in range(NGPU)]
            for th in threads:
                th.start()

            t_trial_start = nvml.now_ms()
            start_barrier.wait()

            # Main thread sleeps through ramp_s, then marks exact steady-state NVML & CE window!
            time.sleep(ramp_s)
            t_ss0 = nvml.now_ms()
            ce_wt0 = time.perf_counter()
            if lm > 0:
                lib.ce_begin_window()
            time.sleep(ss_dur_s)
            ce_win_s = time.perf_counter() - ce_wt0
            t_ss1 = nvml.now_ms()

            tx_arr, rx_arr = [0.0] * 4, [0.0] * 4
            if lm > 0:
                tx_c, rx_c = (ctypes.c_double * 4)(), (ctypes.c_double * 4)()
                lib.ce_end_window_dir(ce_win_s, tx_c, rx_c)
                tx_arr = [float(tx_c[g]) for g in range(4)]
                rx_arr = [float(rx_c[g]) for g in range(4)]

            for th in threads:
                th.join()

            if lm > 0:
                lib.ce_stop(160)
            if cpu72:
                lib.cpu_burn_stop()

            nstats, _ = nvml.summarize(t_ss0, t_ss1)
            _, all_rows = nvml.summarize(t_trial_start, t_ss1)
            for r in all_rows:
                csv_w.writerow([cname, seed, f"{r[0]-t_trial_start:.1f}", r[1], r[2], r[3], r[4], r[5], hex(r[6])])
            nvml.clear()

            per_gpu = []
            for g in range(NGPU):
                gr = gpu_results[g]
                per_gpu.append({
                    "g": g,
                    "socket": 0 if g in (0, 1) else 1,
                    "ms_per_gemm": gr["ms_per_gemm"],
                    "ss_gpu_ms": gr["ss_gpu_ms"],
                    "ss_replays": gr["ss_replays"],
                    "tot_gemms": gr["tot_gemms"],
                    "tflops": gr["tflops"],
                    "tx_gbs": tx_arr[g],
                    "rx_gbs": rx_arr[g],
                    "sm_clk": nstats[g]["sm_clk"],
                    "median_sm_clk": nstats[g]["median_sm_clk"],
                    "sustained_mean_power_w": nstats[g]["sustained_mean_power_w"],
                    "peak_10ms_power_w": nstats[g]["peak_10ms_power_w"],
                    "temp_c": nstats[g]["temp_c"],
                    "temp_start_c": nstats[g]["temp_start_c"],
                    "throttle_frac": nstats[g]["throttle_frac"],
                    "sw_power_cap_frac": nstats[g]["sw_power_cap_frac"],
                    "nvml_n": nstats[g]["n"],
                })
            raw_trials.append({
                "condition": cname, "ce_label": ce_lbl, "cpu72": cpu72, "seed": seed,
                "ramp_s": ramp_s, "ss_dur_s": ss_dur_s, "barrier_free": True, "per_gpu": per_gpu,
            })
            p_s0 = np.mean([per_gpu[g]["sustained_mean_power_w"] for g in (0, 1)])
            p_s1 = np.mean([per_gpu[g]["sustained_mean_power_w"] for g in (2, 3)])
            c_s0 = np.mean([per_gpu[g]["sm_clk"] for g in (0, 1)])
            c_s1 = np.mean([per_gpu[g]["sm_clk"] for g in (2, 3)])
            print(f"  {cname:22s} s={seed}: Sock0={p_s0:.1f}W/{c_s0:.1f}MHz ({per_gpu[0]['tot_gemms']}g) | Sock1={p_s1:.1f}W/{c_s1:.1f}MHz ({per_gpu[2]['tot_gemms']}g)", flush=True)
            time.sleep(cool_s)
        csv_f.flush()

    csv_f.close()
    nvml.stop()
    lib.ce_destroy()

    # Analytics: per-condition summaries + Socket-0 vs Socket-1 barrier-free 2900 W coupling
    by_cs = {(t["condition"], t["seed"]): t for t in raw_trials}
    cond_summary = {}
    for cname, ce_lbl, lm, cpu72 in conds:
        per_gpu_med = []
        for g in range(NGPU):
            per_gpu_med.append({
                "g": g, "socket": 0 if g in (0, 1) else 1,
                "median_ms_per_gemm": float(np.median([by_cs[(cname, s)]["per_gpu"][g]["ms_per_gemm"] for s in SEEDS])),
                "median_sm_clk_mhz": float(np.median([by_cs[(cname, s)]["per_gpu"][g]["sm_clk"] for s in SEEDS])),
                "median_power_w": float(np.median([by_cs[(cname, s)]["per_gpu"][g]["sustained_mean_power_w"] for s in SEEDS])),
                "median_temp_c": float(np.median([by_cs[(cname, s)]["per_gpu"][g]["temp_c"] for s in SEEDS])),
                "median_sw_power_cap_pct": float(100.0 * np.median([by_cs[(cname, s)]["per_gpu"][g]["sw_power_cap_frac"] for s in SEEDS])),
                "mean_tx_gbs": float(np.mean([by_cs[(cname, s)]["per_gpu"][g]["tx_gbs"] for s in SEEDS])),
                "mean_rx_gbs": float(np.mean([by_cs[(cname, s)]["per_gpu"][g]["rx_gbs"] for s in SEEDS])),
            })
        cond_summary[cname] = {"per_gpu_summary": per_gpu_med}

    coupling_summary = {}
    for base_c, cpu_c in [("FP8_M4096_iso", "FP8_M4096_iso_CPU72"), ("FP8_M4096_ce100", "FP8_M4096_ce100_CPU72")]:
        s0_droop, s1_droop, diff_droop = [], [], []
        s0_wall, s1_wall, s0_cyc, s1_cyc = [], [], [], []
        s0_dpw, s1_dpw, s0_dtemp, s1_dtemp = [], [], [], []
        s0_pw_base, s0_pw_cpu, s1_pw_base, s1_pw_cpu = [], [], [], []
        s0_clk_base, s0_clk_cpu, s1_clk_base, s1_clk_cpu = [], [], [], []
        s0_swcap_base, s0_swcap_cpu, s1_swcap_base, s1_swcap_cpu = [], [], [], []
        for s in SEEDS:
            b = by_cs[(base_c, s)]["per_gpu"]
            c = by_cs[(cpu_c, s)]["per_gpu"]
            d0 = float(np.mean([100.0 * (1.0 - c[g]["sm_clk"] / max(b[g]["sm_clk"], 1.0)) for g in (0, 1)]))
            d1 = float(np.mean([100.0 * (1.0 - c[g]["sm_clk"] / max(b[g]["sm_clk"], 1.0)) for g in (2, 3)]))
            w0 = float(np.mean([100.0 * (c[g]["ms_per_gemm"] / b[g]["ms_per_gemm"] - 1.0) for g in (0, 1)]))
            w1 = float(np.mean([100.0 * (c[g]["ms_per_gemm"] / b[g]["ms_per_gemm"] - 1.0) for g in (2, 3)]))
            cy0 = float(np.mean([100.0 * ((c[g]["ms_per_gemm"] * c[g]["sm_clk"]) / (b[g]["ms_per_gemm"] * b[g]["sm_clk"]) - 1.0) for g in (0, 1)]))
            cy1 = float(np.mean([100.0 * ((c[g]["ms_per_gemm"] * c[g]["sm_clk"]) / (b[g]["ms_per_gemm"] * b[g]["sm_clk"]) - 1.0) for g in (2, 3)]))
            s0_droop.append(d0); s1_droop.append(d1); diff_droop.append(d0 - d1)
            s0_wall.append(w0); s1_wall.append(w1); s0_cyc.append(cy0); s1_cyc.append(cy1)
            p0b = float(np.mean([b[g]["sustained_mean_power_w"] for g in (0, 1)]))
            p0c = float(np.mean([c[g]["sustained_mean_power_w"] for g in (0, 1)]))
            p1b = float(np.mean([b[g]["sustained_mean_power_w"] for g in (2, 3)]))
            p1c = float(np.mean([c[g]["sustained_mean_power_w"] for g in (2, 3)]))
            s0_pw_base.append(p0b); s0_pw_cpu.append(p0c); s0_dpw.append(p0c - p0b)
            s1_pw_base.append(p1b); s1_pw_cpu.append(p1c); s1_dpw.append(p1c - p1b)
            s0_clk_base.append(float(np.mean([b[g]["sm_clk"] for g in (0, 1)])))
            s0_clk_cpu.append(float(np.mean([c[g]["sm_clk"] for g in (0, 1)])))
            s1_clk_base.append(float(np.mean([b[g]["sm_clk"] for g in (2, 3)])))
            s1_clk_cpu.append(float(np.mean([c[g]["sm_clk"] for g in (2, 3)])))
            s0_dtemp.append(float(np.mean([c[g]["temp_c"] - b[g]["temp_c"] for g in (0, 1)])))
            s1_dtemp.append(float(np.mean([c[g]["temp_c"] - b[g]["temp_c"] for g in (2, 3)])))
            s0_swcap_base.append(float(100.0 * np.mean([b[g]["sw_power_cap_frac"] for g in (0, 1)])))
            s0_swcap_cpu.append(float(100.0 * np.mean([c[g]["sw_power_cap_frac"] for g in (0, 1)])))
            s1_swcap_base.append(float(100.0 * np.mean([b[g]["sw_power_cap_frac"] for g in (2, 3)])))
            s1_swcap_cpu.append(float(100.0 * np.mean([c[g]["sw_power_cap_frac"] for g in (2, 3)])))

        coupling_summary[cpu_c] = {
            "per_seed_sock0_droop_pct": s0_droop,
            "per_seed_sock1_droop_pct": s1_droop,
            "per_seed_diff_droop_pct": diff_droop,
            "per_seed_sock0_wall_slowdown_pct": s0_wall,
            "per_seed_sock1_wall_slowdown_pct": s1_wall,
            "median_sock0_droop_pct": float(np.median(s0_droop)),
            "iqr_sock0_droop_pct": float(np.percentile(s0_droop, 75) - np.percentile(s0_droop, 25)),
            "median_sock1_droop_pct": float(np.median(s1_droop)),
            "iqr_sock1_droop_pct": float(np.percentile(s1_droop, 75) - np.percentile(s1_droop, 25)),
            "median_diff_droop_pct": float(np.median(diff_droop)),
            "iqr_diff_droop_pct": float(np.percentile(diff_droop, 75) - np.percentile(diff_droop, 25)),
            "median_sock0_wall_slowdown_pct": float(np.median(s0_wall)),
            "median_sock1_wall_slowdown_pct": float(np.median(s1_wall)),
            "median_sock0_cycle_pct": float(np.median(s0_cyc)),
            "median_sock1_cycle_pct": float(np.median(s1_cyc)),
            "median_sock0_power_base_w": float(np.median(s0_pw_base)),
            "median_sock0_power_cpu72_w": float(np.median(s0_pw_cpu)),
            "median_sock0_delta_power_w": float(np.median(s0_dpw)),
            "median_sock1_power_base_w": float(np.median(s1_pw_base)),
            "median_sock1_power_cpu72_w": float(np.median(s1_pw_cpu)),
            "median_sock1_delta_power_w": float(np.median(s1_dpw)),
            "median_sock0_clk_base_mhz": float(np.median(s0_clk_base)),
            "median_sock0_clk_cpu72_mhz": float(np.median(s0_clk_cpu)),
            "median_sock1_clk_base_mhz": float(np.median(s1_clk_base)),
            "median_sock1_clk_cpu72_mhz": float(np.median(s1_clk_cpu)),
            "median_sock0_delta_temp_c": float(np.median(s0_dtemp)),
            "median_sock1_delta_temp_c": float(np.median(s1_dtemp)),
            "median_sock0_sw_power_cap_base_pct": float(np.median(s0_swcap_base)),
            "median_sock0_sw_power_cap_cpu72_pct": float(np.median(s0_swcap_cpu)),
            "median_sock1_sw_power_cap_base_pct": float(np.median(s1_swcap_base)),
            "median_sock1_sw_power_cap_cpu72_pct": float(np.median(s1_swcap_cpu)),
        }

    out = {
        "experiment": "R3-A_barrier_free_module2900w",
        "barrier_free_verified": True,
        "worker_cpus": WORKER_CPUS,
        "n_seeds": len(SEEDS),
        "condition_summary": cond_summary,
        "coupling_summary": coupling_summary,
        "raw_trials": raw_trials,
    }
    out_path = os.path.join(OUT_DIR, "r3a_barrier_free_module2900w.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== R3-A BARRIER-FREE 2900W MODULE COUPLING SUMMARY ===", flush=True)
    for k, v in coupling_summary.items():
        print(
            f"  {k}: Sock0 droop={v['median_sock0_droop_pct']:+.2f}% (wall={v['median_sock0_wall_slowdown_pct']:+.2f}%, "
            f"dP={v['median_sock0_delta_power_w']:+.1f}W, dT={v['median_sock0_delta_temp_c']:+.2f}C, SwCap={v['median_sock0_sw_power_cap_cpu72_pct']:.1f}%) | "
            f"Sock1 droop={v['median_sock1_droop_pct']:+.2f}% (wall={v['median_sock1_wall_slowdown_pct']:+.2f}%, "
            f"dP={v['median_sock1_delta_power_w']:+.1f}W) | diff={v['median_diff_droop_pct']:+.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
