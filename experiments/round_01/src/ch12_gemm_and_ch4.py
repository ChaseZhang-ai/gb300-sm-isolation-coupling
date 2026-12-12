#!/usr/bin/env python3
"""
Channel 1c (BF16/FP8/NVFP4 GEMMs with >=512 MB cold-L2 weight rotation ring + warm-L2 control,
M0_isolated vs M1_zero_sm_ce_100pct vs M2_sm_p2p_16sm) AND
Channel 4 (Sustained >=6.5s steady-state power & DVFS telemetry across BF16/FP8/NVFP4 M=4096).
Runs across all 4 GB300 GPUs simultaneously inside sglang cu13 container using libce_driver.so.
"""
import os
import sys
import json
import time
import math
import ctypes
import random
import threading
import subprocess
import glob
import numpy as np
import torch
import flashinfer
import pynvml

os.environ.setdefault("OMP_NUM_THREADS", "4")

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "artifacts"
LIB_PATH = sys.argv[2] if len(sys.argv) > 2 else "./libce_driver.so"
os.makedirs(OUT_DIR, exist_ok=True)

NGPU = 4
N_DIM = 8192
K_DIM = 8192
M_LIST = [64, 256, 1024, 4096]
SEEDS = [0, 1, 2, 3, 4]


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
                sm_clk = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
                mem_clk = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)
                pwr_mw = pynvml.nvmlDeviceGetPowerUsage(h)
                temp_c = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                thr = pynvml.nvmlDeviceGetCurrentClocksEventReasons(h)
                batch.append((t_ms, g, sm_clk, mem_clk, pwr_mw, temp_c, thr))
            with self.lock:
                self.samples.extend(batch)
            time.sleep(self.interval_s)

    def clear(self):
        with self.lock:
            self.samples.clear()

    def get_window(self, t0_ms, t1_ms):
        with self.lock:
            return [s for s in self.samples if t0_ms <= s[0] <= t1_ms]

    def summarize(self, t0_ms, t1_ms):
        rows = self.get_window(t0_ms, t1_ms)
        out = []
        for g in range(self.ngpu):
            gr = [r for r in rows if r[1] == g]
            if not gr:
                out.append({"sm_clock_mhz": 0.0, "mem_clock_mhz": 0.0, "power_w": 0.0, "max_power_w": 0.0, "temp_c": 0.0, "throttle_frac": 0.0, "n": 0})
                continue
            sm = [r[2] for r in gr]
            mem = [r[3] for r in gr]
            pw = [r[4] / 1000.0 for r in gr]
            tc = [r[5] for r in gr]
            thr = [1.0 if (r[6] & ~0x3) != 0 else 0.0 for r in gr]
            # Linear slope of temp_c vs time (C/s)
            ts = np.array([(r[0] - gr[0][0]) / 1000.0 for r in gr], dtype=np.float64)
            slope = float(np.polyfit(ts, np.array(tc, dtype=np.float64), 1)[0]) if len(gr) >= 3 and ts[-1] > 0.1 else 0.0
            out.append({
                "sm_clock_mhz": float(np.mean(sm)),
                "median_sm_clock_mhz": float(np.median(sm)),
                "mem_clock_mhz": float(np.mean(mem)),
                "power_w": float(np.mean(pw)),
                "max_power_w": float(np.max(pw)),
                "temp_c": float(np.mean(tc)),
                "max_temp_c": float(np.max(tc)),
                "temp_slope_c_per_s": slope,
                "throttle_frac": float(np.mean(thr)),
                "throttle_reasons_or": int(np.bitwise_or.reduce([r[6] for r in gr])),
                "n": len(gr),
            })
        return out

    def stop(self):
        self.running = False
        if self.thr is not None:
            self.thr.join(timeout=2.0)
        pynvml.nvmlShutdown()


def load_ce_lib():
    lib = ctypes.CDLL(LIB_PATH)
    lib.ce_init.restype = ctypes.c_int
    lib.ce_start.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.ce_start.restype = ctypes.c_int
    lib.ce_begin_window.argtypes = []
    lib.ce_end_window.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    lib.ce_stop.argtypes = [ctypes.c_int]
    lib.ce_destroy.argtypes = []
    rc = lib.ce_init()
    assert rc == 0, f"ce_init failed with rc={rc}"
    return lib


def build_gemm_ring(prec, M, N, K, cold_l2=True):
    """Allocate per-GPU inputs and rotated weight rings (>=512 MB when cold_l2=True)."""
    if prec == "BF16":
        R = 4 if cold_l2 else 1  # 4 * 8192*8192*2 = 536.9 MB
    elif prec == "FP8":
        R = 8 if cold_l2 else 1  # 8 * 8192*8192*1 = 536.9 MB
    elif prec == "NVFP4":
        R = 14 if cold_l2 else 1  # 14 * (33.55 + 4.19) MB = 528.5 MB
    else:
        raise ValueError(prec)

    data = []
    byte_per_gemm = 0
    for g in range(NGPU):
        with torch.cuda.device(g):
            dev = torch.device(f"cuda:{g}")
            if prec == "BF16":
                A = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.02
                Bs = [torch.randn((K, N), dtype=torch.bfloat16, device=dev) * 0.02 for _ in range(R)]
                C = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                data.append((A, Bs, C, None, None, None))
                byte_per_gemm = (M * K + K * N + M * N) * 2
            elif prec == "FP8":
                A = (torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn)
                Bs = [(torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn).t() for _ in range(R)]
                sa = torch.tensor(1.0, dtype=torch.float32, device=dev)
                sb = torch.tensor(1.0, dtype=torch.float32, device=dev)
                C = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                data.append((A, Bs, C, sa, sb, None))
                byte_per_gemm = M * K * 1 + K * N * 1 + M * N * 2
            elif prec == "NVFP4":
                A_bf = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.05
                gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
                A_fp4, A_sf = flashinfer.fp4_quantize(A_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                Bs = []
                B_sfs = []
                for _ in range(R):
                    B_bf = torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.05
                    b_q, b_sf = flashinfer.fp4_quantize(B_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                    Bs.append(b_q)
                    B_sfs.append(b_sf)
                alpha = torch.tensor(1.0, dtype=torch.float32, device=dev)
                C = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                data.append((A_fp4, Bs, C, A_sf, B_sfs, alpha))
                byte_per_gemm = (A_fp4.numel() * A_fp4.element_size() + A_sf.numel() * A_sf.element_size()
                                 + Bs[0].numel() * Bs[0].element_size() + B_sfs[0].numel() * B_sfs[0].element_size()
                                 + C.numel() * C.element_size())
    return data, R, byte_per_gemm


def run_one_gemm(prec, item, r_idx, nvfp4_backend="cutlass", nvfp4_transpose_b=True):
    A, Bs, C, s1, s2, alpha = item
    if prec == "BF16":
        torch.matmul(A, Bs[r_idx], out=C)
    elif prec == "FP8":
        torch._scaled_mm(A, Bs[r_idx], scale_a=s1, scale_b=s2, out_dtype=torch.bfloat16, out=C)
    elif prec == "NVFP4":
        b_arg = Bs[r_idx].t() if nvfp4_transpose_b else Bs[r_idx]
        bsf_arg = s2[r_idx].t() if nvfp4_transpose_b else s2[r_idx]
        flashinfer.mm_fp4(A, b_arg, s1, bsf_arg, alpha=alpha, out_dtype=torch.bfloat16, out=C, backend=nvfp4_backend, use_nvfp4=True)


def detect_nvfp4_backend():
    for bk in ["trtllm", "cutlass", "cute-dsl", "cudnn"]:
        try:
            for g in range(NGPU):
                with torch.cuda.device(g):
                    dev = torch.device(f"cuda:{g}")
                    gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
                    B_bf = torch.randn((8192, 8192), dtype=torch.bfloat16, device=dev) * 0.05
                    B_q, B_sf = flashinfer.fp4_quantize(B_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                    alpha = torch.tensor(1.0, dtype=torch.float32, device=dev)
                    for M_chk in ([64, 256, 1024, 4096] if g == 0 else [256]):
                        A_bf = torch.randn((M_chk, 8192), dtype=torch.bfloat16, device=dev) * 0.05
                        A_q, A_sf = flashinfer.fp4_quantize(A_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                        C = torch.empty((M_chk, 8192), dtype=torch.bfloat16, device=dev)
                        flashinfer.mm_fp4(A_q, B_q.t(), A_sf, B_sf.t(), alpha=alpha, out_dtype=torch.bfloat16, out=C, backend=bk, use_nvfp4=True)
                    torch.cuda.synchronize(g)
            print(f"Verified NVFP4 backend='{bk}' across all 4 GPUs & M=64..4096!", flush=True)
            return bk, True
        except Exception as e:
            print(f"NVFP4 backend='{bk}' failed: {e}", flush=True)
    raise RuntimeError("No NVFP4 backend succeeded!")


def capture_sass_and_kernels(nvfp4_backend, nvfp4_tb, out_path):
    """Record exact kernel names via torch.profiler + cuobjdump SASS checks for BF16, FP8, NVFP4."""
    lines = ["=== Channel 1c & Channel 3 Kernel Identity & SASS Verification ===\n"]
    for prec in ["BF16", "FP8", "NVFP4"]:
        data, R, bpg = build_gemm_ring(prec, 1024, N_DIM, K_DIM, cold_l2=False)
        for _ in range(3):
            run_one_gemm(prec, data[0], 0, nvfp4_backend, nvfp4_tb)
        torch.cuda.synchronize(0)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            run_one_gemm(prec, data[0], 0, nvfp4_backend, nvfp4_tb)
            torch.cuda.synchronize(0)
        knames = []
        for evt in prof.key_averages():
            if evt.device_time_total > 0:
                knames.append(f"  kernel={evt.key} | cuda_us={evt.device_time_total:.1f}")
        lines.append(f"[{prec} M=1024 N={N_DIM} K={K_DIM} backend={nvfp4_backend if prec=='NVFP4' else 'cuBLASLt'}]")
        lines.extend(knames[:8])
        lines.append("")
        del data
        torch.cuda.empty_cache()

    # Check compiled FlashInfer / CUTLASS .so in cache for tcgen05 / UTCMMA SASS
    so_candidates = glob.glob("/work/cache/**/*.so", recursive=True) + glob.glob("/root/.cache/flashinfer/**/*.so", recursive=True)
    lines.append(f"[FlashInfer/CUTLASS JIT .so files found: {len(so_candidates)}]")
    for so in so_candidates[:4]:
        lines.append(f"  Inspecting SASS of {so}:")
        try:
            out = subprocess.check_output(["cuobjdump", "-sass", so], stderr=subprocess.STDOUT, text=True, timeout=30)
            utcmma = [ln.strip() for ln in out.splitlines() if "UTCMMA" in ln or "UTCQMMA" in ln or "UMMA" in ln or "tcgen05" in ln or "Function :" in ln]
            lines.extend(["    " + x for x in utcmma[:20]])
        except Exception as e:
            lines.append(f"    cuobjdump error: {e}")

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote initial SASS & kernel identity log to {out_path}")


def main():
    nvfp4_bk, nvfp4_tb = detect_nvfp4_backend()
    capture_sass_and_kernels(nvfp4_bk, nvfp4_tb, os.path.join(OUT_DIR, "ch12_sass_verification.txt"))

    ce = load_ce_lib()
    nvml = NvmlMonitor(NGPU, interval_s=0.01)
    nvml.start()

    streams = [torch.cuda.Stream(device=g) for g in range(NGPU)]
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]

    # Pre-allocate all GEMM rings and calibrate iterations for >= 0.55 s active GPU execution
    # To stay well within 276 GiB HBM, we allocate per-precision rings cleanly
    gemm_configs = []
    for prec in ["BF16", "FP8", "NVFP4"]:
        for M in M_LIST:
            gemm_configs.append((prec, M, True))
    # Explicit warm-L2 control at NVFP4 M=256
    gemm_configs.append(("NVFP4", 256, False))

    # Allocate all rings once and capture per-GPU CUDA Graphs (1 full ring pass per replay) to eliminate Python launch overhead!
    rings = {}
    graphs = {}
    graph_gemms = {}
    cal_replays = {}
    byte_vol = {}
    print("Allocating rings, capturing CUDA Graphs, and calibrating for >=0.55s active window...", flush=True)
    for cfg in gemm_configs:
        prec, M, cold = cfg
        data, R, bpg = build_gemm_ring(prec, M, N_DIM, K_DIM, cold_l2=cold)
        rings[cfg] = (data, R, bpg)
        byte_vol[cfg] = bpg
        # Number of GEMMs per graph capture: enough to span >= 1 full ring and >= ~0.5 ms
        mult = max(1, (32 // R)) if M <= 256 else max(1, (8 // R))
        g_steps = R * mult
        graph_gemms[cfg] = g_steps
        cfg_graphs = []
        can_graph = True
        for g in range(NGPU):
            with torch.cuda.device(g):
                s = streams[g]
                with torch.cuda.stream(s):
                    for w in range(R + 4):
                        run_one_gemm(prec, data[g], w % R, nvfp4_bk, nvfp4_tb)
                s.synchronize()
                try:
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, stream=s):
                        for st_i in range(g_steps):
                            run_one_gemm(prec, data[g], st_i % R, nvfp4_bk, nvfp4_tb)
                    s.synchronize()
                    cfg_graphs.append(gr)
                except Exception as e:
                    print(f"  [Note] CUDAGraph fallback for {cfg} gpu{g}: {e}", flush=True)
                    can_graph = False
                    break
        graphs[cfg] = cfg_graphs if can_graph else None

        # Calibrate replays on GPU 0 for >= 0.55s
        with torch.cuda.device(0):
            s = streams[0]
            with torch.cuda.stream(s):
                if graphs[cfg] is not None:
                    graphs[cfg][0].replay()
                else:
                    for st_i in range(g_steps):
                        run_one_gemm(prec, data[0], st_i % R, nvfp4_bk, nvfp4_tb)
            s.synchronize()
            probe_reps = 5
            ev0[0].record(s)
            with torch.cuda.stream(s):
                for _ in range(probe_reps):
                    if graphs[cfg] is not None:
                        graphs[cfg][0].replay()
                    else:
                        for st_i in range(g_steps):
                            run_one_gemm(prec, data[0], st_i % R, nvfp4_bk, nvfp4_tb)
            ev1[0].record(s)
            ev1[0].synchronize()
            dt_rep = (ev0[0].elapsed_time(ev1[0]) / 1000.0) / probe_reps
            dt_gemm = dt_rep / g_steps
            reps = max(5, int(math.ceil(0.55 / dt_rep)))
            cal_replays[cfg] = reps
            tflops = (2.0 * M * N_DIM * K_DIM) / dt_gemm / 1e12
            bw = bpg / dt_gemm / 1e9
            print(f"  {prec:5s} M={M:4d} cold={str(cold):5s} graph={graphs[cfg] is not None}: {dt_gemm*1e3:.4f} ms/gemm ({tflops:6.1f} TFLOPS, {bw:6.1f} GB/s), g_steps={g_steps}, reps={reps} ({reps*g_steps} gemms)", flush=True)

    conds_1c = []
    for (prec, M, cold) in gemm_configs:
        conds_1c.append((prec, M, cold, "M0_isolated", 0))
        conds_1c.append((prec, M, cold, "M1_zero_sm_ce_100pct", 1))
        if cold and ((prec == "NVFP4" and M == 256) or (prec == "BF16" and M == 4096)):
            conds_1c.append((prec, M, cold, "M2_sm_p2p_16sm", 2))

    # 3s thermal pre-warm
    print("Running 3s GPU thermal pre-warm...")
    t_pw = time.perf_counter()
    data_pw, R_pw, _ = rings[("BF16", 4096, True)]
    while time.perf_counter() - t_pw < 3.0:
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                for k in range(4):
                    run_one_gemm("BF16", data_pw[g], k % R_pw, nvfp4_bk)
        for g in range(NGPU):
            streams[g].synchronize()

    trials_1c = []
    for seed in SEEDS:
        order = list(range(len(conds_1c)))
        random.Random(2000 + seed).shuffle(order)
        print(f"=== Channel 1c Seed {seed} ({len(conds_1c)} conditions) ===", flush=True)
        for idx in order:
            prec, M, cold, mode_name, ce_mode = conds_1c[idx]
            cfg = (prec, M, cold)
            data, R, bpg = rings[cfg]
            g_steps = graph_gemms[cfg]
            reps = cal_replays[cfg]
            iters = reps * g_steps
            cfg_gr = graphs[cfg]

            # Warmup
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                    if cfg_gr is not None:
                        for _ in range(2):
                            cfg_gr[g].replay()
                    else:
                        for w in range(10):
                            run_one_gemm(prec, data[g], w % R, nvfp4_bk, nvfp4_tb)
            for g in range(NGPU):
                streams[g].synchronize()

            if ce_mode != 0:
                ce.ce_start(ce_mode, 250)

            t_nvml_0 = nvml.now_ms()
            tw0 = time.perf_counter()
            if ce_mode != 0:
                ce.ce_begin_window()

            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                    ev0[g].record(streams[g])
                    if cfg_gr is not None:
                        for _ in range(reps):
                            cfg_gr[g].replay()
                    else:
                        for it in range(iters):
                            run_one_gemm(prec, data[g], it % R, nvfp4_bk, nvfp4_tb)
                    ev1[g].record(streams[g])
            for g in range(NGPU):
                ev1[g].synchronize()

            win_s = time.perf_counter() - tw0
            nvl_arr = (ctypes.c_double * NGPU)()
            if ce_mode != 0:
                ce.ce_end_window(win_s, nvl_arr)
            t_nvml_1 = nvml.now_ms()

            if ce_mode != 0:
                ce.ce_stop(250)

            nstats = nvml.summarize(t_nvml_0, t_nvml_1)
            el_s = [ev0[g].elapsed_time(ev1[g]) / 1000.0 for g in range(NGPU)]
            tflops = [(2.0 * M * N_DIM * K_DIM * iters) / el_s[g] / 1e12 for g in range(NGPU)]
            comp_bw = [(bpg * iters) / el_s[g] / 1e9 for g in range(NGPU)]
            trials_1c.append({
                "seed": seed,
                "precision": prec,
                "M": M,
                "N": N_DIM,
                "K": K_DIM,
                "cold_l2": cold,
                "comm_mode": mode_name,
                "iters": iters,
                "bytes_per_gemm": bpg,
                "elapsed_s": el_s,
                "tflops": tflops,
                "comp_bw_gbs": comp_bw,
                "nvl_bw_gbs": [float(nvl_arr[g]) for g in range(NGPU)],
                "sm_clock_mhz": [nstats[g]["sm_clock_mhz"] for g in range(NGPU)],
                "power_w": [nstats[g]["power_w"] for g in range(NGPU)],
                "temp_c": [nstats[g]["temp_c"] for g in range(NGPU)],
            })
            nvml.clear()
            time.sleep(0.5)

    with open(os.path.join(OUT_DIR, "ch12_gemm_overlap_ce.json"), "w") as f:
        json.dump({
            "nvfp4_backend": nvfp4_bk,
            "N": N_DIM, "K": K_DIM,
            "trials": trials_1c,
        }, f, indent=2)
    print(f"Saved {len(trials_1c)} Channel 1c CE/SM-P2P trials.", flush=True)

    # =========================================================================
    # CHANNEL 4: Sustained >=6.5 s Steady-State Power & DVFS Coupling
    # =========================================================================
    print("\n=== Starting Channel 4: Sustained 6.5s Steady-State DVFS & Power ===", flush=True)
    ch4_conds = [
        ("BF16_M4096_iso", "BF16", 0),
        ("BF16_M4096_ce100", "BF16", 1),
        ("FP8_M4096_iso", "FP8", 0),
        ("FP8_M4096_ce100", "FP8", 1),
        ("NVFP4_M4096_iso", "NVFP4", 0),
        ("NVFP4_M4096_ce100", "NVFP4", 1),
    ]
    ch4_trials = []
    ts_csv_path = os.path.join(OUT_DIR, "ch4_nvml_timeseries.csv")
    ts_f = open(ts_csv_path, "w")
    ts_f.write("seed,condition,gpu_id,t_rel_ms,sm_clock_mhz,mem_clock_mhz,power_mw,temp_c,throttle_reasons\n")

    # Determine batch size of graph replays per timing step (~100 ms per step for Ch 4)
    step_reps = {}
    for prec in ["BF16", "FP8", "NVFP4"]:
        cfg4 = (prec, 4096, True)
        step_reps[prec] = max(2, cal_replays[cfg4] // 5)

    for seed in SEEDS:
        order = list(range(len(ch4_conds)))
        random.Random(4000 + seed).shuffle(order)
        print(f"=== Channel 4 Seed {seed} ===", flush=True)
        for idx in order:
            cname, prec, ce_mode = ch4_conds[idx]
            cfg4 = (prec, 4096, True)
            data, R, bpg = rings[cfg4]
            cfg_gr = graphs[cfg4]
            g_steps = graph_gemms[cfg4]
            sr = step_reps[prec]

            # Warmup
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                    if cfg_gr is not None:
                        for _ in range(2):
                            cfg_gr[g].replay()
                    else:
                        for w in range(10):
                            run_one_gemm(prec, data[g], w % R, nvfp4_bk, nvfp4_tb)
            for g in range(NGPU):
                streams[g].synchronize()

            if ce_mode != 0:
                ce.ce_start(1, 250)

            nvml.clear()
            t_trial_nvml_0 = nvml.now_ms()
            t_trial_start = time.perf_counter()

            # Phase A: First 1.5 s ramp (active compute, discarded from steady-state)
            while (time.perf_counter() - t_trial_start) < 1.5:
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                        if cfg_gr is not None:
                            for _ in range(sr):
                                cfg_gr[g].replay()
                        else:
                            for it in range(sr * g_steps):
                                run_one_gemm(prec, data[g], it % R, nvfp4_bk, nvfp4_tb)
                for g in range(NGPU):
                    streams[g].synchronize()

            # Phase B: Final >= 5.0 s steady-state window ([1.5s, >=6.5s])
            t_steady_nvml_0 = nvml.now_ms()
            t_steady_start = time.perf_counter()
            if ce_mode != 0:
                ce.ce_begin_window()
            steady_gemms = 0
            steady_gpu_s = [0.0] * NGPU
            while (time.perf_counter() - t_steady_start) < 5.0:
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                        ev0[g].record(streams[g])
                        if cfg_gr is not None:
                            for _ in range(sr):
                                cfg_gr[g].replay()
                        else:
                            for it in range(sr * g_steps):
                                run_one_gemm(prec, data[g], it % R, nvfp4_bk, nvfp4_tb)
                        ev1[g].record(streams[g])
                for g in range(NGPU):
                    ev1[g].synchronize()
                    steady_gpu_s[g] += ev0[g].elapsed_time(ev1[g]) / 1000.0
                steady_gemms += sr * g_steps

            steady_wall_s = time.perf_counter() - t_steady_start
            nvl_arr = (ctypes.c_double * NGPU)()
            if ce_mode != 0:
                ce.ce_end_window(steady_wall_s, nvl_arr)
            t_steady_nvml_1 = nvml.now_ms()
            total_dur_s = time.perf_counter() - t_trial_start

            if ce_mode != 0:
                ce.ce_stop(250)

            # Save full 10 ms time series for this trial
            full_rows = nvml.get_window(t_trial_nvml_0, t_steady_nvml_1)
            for r in full_rows:
                ts_f.write(f"{seed},{cname},{r[1]},{r[0]-t_trial_nvml_0:.2f},{r[2]},{r[3]},{r[4]},{r[5]},{r[6]}\n")
            ts_f.flush()

            sstats = nvml.summarize(t_steady_nvml_0, t_steady_nvml_1)
            ms_per_gemm = [(steady_gpu_s[g] / steady_gemms) * 1000.0 for g in range(NGPU)]
            tflops = [(2.0 * 4096 * N_DIM * K_DIM * steady_gemms) / steady_gpu_s[g] / 1e12 for g in range(NGPU)]
            ch4_trials.append({
                "seed": seed,
                "condition": cname,
                "precision": prec,
                "ce_mode": "CE_100pct" if ce_mode else "CE_0pct",
                "total_active_s": total_dur_s,
                "steady_wall_s": steady_wall_s,
                "steady_gemms": steady_gemms,
                "ms_per_gemm": ms_per_gemm,
                "tflops": tflops,
                "nvl_bw_gbs": [float(nvl_arr[g]) for g in range(NGPU)],
                "sm_clock_mhz": [sstats[g]["sm_clock_mhz"] for g in range(NGPU)],
                "median_sm_clock_mhz": [sstats[g]["median_sm_clock_mhz"] for g in range(NGPU)],
                "mem_clock_mhz": [sstats[g]["mem_clock_mhz"] for g in range(NGPU)],
                "power_w": [sstats[g]["power_w"] for g in range(NGPU)],
                "max_power_w": [sstats[g]["max_power_w"] for g in range(NGPU)],
                "temp_c": [sstats[g]["temp_c"] for g in range(NGPU)],
                "temp_slope_c_per_s": [sstats[g]["temp_slope_c_per_s"] for g in range(NGPU)],
                "throttle_frac": [sstats[g]["throttle_frac"] for g in range(NGPU)],
                "throttle_reasons_or": [sstats[g]["throttle_reasons_or"] for g in range(NGPU)],
            })
            print(f"  [seed {seed}] {cname:18s}: {np.mean(tflops):6.1f} TFLOPS | clk={np.mean([s['sm_clock_mhz'] for s in sstats]):.1f} MHz | pwr={np.mean([s['power_w'] for s in sstats]):.1f} W (max {np.max([s['max_power_w'] for s in sstats]):.1f} W) | T={np.mean([s['temp_c'] for s in sstats]):.1f} C | NVL={np.mean([nvl_arr[g] for g in range(NGPU)]):.1f} GB/s", flush=True)
            nvml.clear()
            # Full 2.0 s cooldown between Channel 4 trials per spec!
            time.sleep(2.0)

    ts_f.close()
    with open(os.path.join(OUT_DIR, "ch4_dvfs_steady_state.json"), "w") as f:
        json.dump({"nvfp4_backend": nvfp4_bk, "trials": ch4_trials}, f, indent=2)

    nvml.stop()
    ce.ce_destroy()
    print("Channel 1c (CE/SM-P2P) and Channel 4 completed successfully!", flush=True)


if __name__ == "__main__":
    main()
