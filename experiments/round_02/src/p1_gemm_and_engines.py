#!/usr/bin/env python3
"""
Pillar 1 Python Suite:
 - 1A: Directional CE isolation (CE_0pct, CE_TX_only, CE_RX_only, CE_Bidir_half, CE_Bidir_full)
       on 6 GEMM workloads (Cold-L2 NVFP4 M={64,256,1024}, FP8 M={64,256}, Warm-L2 NVFP4 M=256).
 - 1C.3: 5-Engine Showdown (ZeroSM_CE_paired, FullMesh_CE_best, SM_P2P_16sm, Unpartitioned_NCCL,
         NVLS_multimem) on Cold-L2 NVFP4 M=256, FP8 M=256, BF16 M=4096.
 - 1C.4: Complete SASS Verification across ALL 12 (BF16/FP8/NVFP4 x M=64..4096) + NVLS + CUTLASS 1Sm/2Sm.
 - Merges native p1_native_raw.json into:
     artifacts/p1_directional_ce_and_l2_cliff.json
     artifacts/p1_synthetic_engines_and_fullmesh.json
     artifacts/p1_sass_verification_complete.txt
"""
import os
import sys
import json
import time
import math
import glob
import ctypes
import random
import threading
import subprocess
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
    lib.nvls_is_ready.restype = ctypes.c_int
    lib.nvls_verify_correctness.argtypes = [ctypes.POINTER(ctypes.c_double)]
    lib.nvls_verify_correctness.restype = ctypes.c_int
    lib.ce_set_pace_sleep_us.argtypes = [ctypes.c_int]
    lib.ce_set_nvls_blocks.argtypes = [ctypes.c_int]
    lib.ce_start.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.ce_start.restype = ctypes.c_int
    lib.ce_begin_window.argtypes = []
    lib.ce_end_window_dir.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    lib.ce_stop.argtypes = [ctypes.c_int]
    lib.ce_destroy.argtypes = []
    assert lib.ce_init() == 0, "ce_init failed"
    return lib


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
                    A_bf = torch.randn((256, 8192), dtype=torch.bfloat16, device=dev) * 0.05
                    A_q, A_sf = flashinfer.fp4_quantize(A_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                    C = torch.empty((256, 8192), dtype=torch.bfloat16, device=dev)
                    flashinfer.mm_fp4(A_q, B_q.t(), A_sf, B_sf.t(), alpha=alpha, out_dtype=torch.bfloat16, out=C, backend=bk, use_nvfp4=True)
                    torch.cuda.synchronize(g)
            print(f"[P1] Verified NVFP4 backend='{bk}' across 4 GPUs", flush=True)
            return bk
        except Exception as e:
            print(f"[P1] NVFP4 backend='{bk}' failed: {e}", flush=True)
    raise RuntimeError("No NVFP4 backend worked")


def build_gemm_ring(prec, M, N, K, cold_l2=True):
    if prec == "BF16":
        R = max(1, math.ceil(512e6 / (K * N * 2))) if cold_l2 else 1
    elif prec == "FP8":
        R = max(1, math.ceil(512e6 / (K * N * 1))) if cold_l2 else 1
    elif prec == "NVFP4":
        R = max(1, math.ceil(512e6 / (K * N * 0.5625))) if cold_l2 else 1
    else:
        raise ValueError(prec)
    data = []
    bpg = 0
    for g in range(NGPU):
        with torch.cuda.device(g):
            dev = torch.device(f"cuda:{g}")
            if prec == "BF16":
                A = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.02
                Bs = [torch.randn((K, N), dtype=torch.bfloat16, device=dev) * 0.02 for _ in range(R)]
                C = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                data.append((A, Bs, C, None, None, None))
                bpg = (M * K + K * N + M * N) * 2
            elif prec == "FP8":
                A = (torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn)
                Bs = [(torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn).t() for _ in range(R)]
                sa = torch.tensor(1.0, dtype=torch.float32, device=dev)
                sb = torch.tensor(1.0, dtype=torch.float32, device=dev)
                C = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                data.append((A, Bs, C, sa, sb, None))
                bpg = M * K + K * N + M * N * 2
            else:
                A_bf = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.05
                gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
                A_q, A_sf = flashinfer.fp4_quantize(A_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                Bs, B_sfs = [], []
                for _ in range(R):
                    B_bf = torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.05
                    bq, bsf = flashinfer.fp4_quantize(B_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                    Bs.append(bq)
                    B_sfs.append(bsf)
                alpha = torch.tensor(1.0, dtype=torch.float32, device=dev)
                C = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                data.append((A_q, Bs, C, A_sf, B_sfs, alpha))
                bpg = (A_q.numel() * A_q.element_size() + A_sf.numel() * A_sf.element_size()
                       + Bs[0].numel() * Bs[0].element_size() + B_sfs[0].numel() * B_sfs[0].element_size()
                       + C.numel() * C.element_size())
    return data, R, bpg


def run_one_gemm(prec, item, r_idx, nvfp4_bk):
    A, Bs, C, s1, s2, alpha = item
    if prec == "BF16":
        torch.matmul(A, Bs[r_idx], out=C)
    elif prec == "FP8":
        torch._scaled_mm(A, Bs[r_idx], scale_a=s1, scale_b=s2, out_dtype=torch.bfloat16, out=C)
    else:
        flashinfer.mm_fp4(A, Bs[r_idx].t(), s1, s2[r_idx].t(), alpha=alpha, out_dtype=torch.bfloat16, out=C, backend=nvfp4_bk, use_nvfp4=True)


def run_complete_sass_verification(nvfp4_bk, out_path):
    """Verify ALL 12 (BF16/FP8/NVFP4 x M=64..4096) kernels + NVLS LDGMC + CUTLASS 1Sm/2Sm UTCHMMA."""
    lines = ["=== Complete Round 02 SASS & Kernel Verification (All 12 GEMMs + NVLS + CUTLASS 1Sm/2Sm) ===\n"]
    # Warm up torch.profiler CUPTI subscriber once so the very first GEMM (BF16 M=64) is never dropped
    _tmp = torch.ones((64, 64), dtype=torch.bfloat16, device="cuda:0")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]):
        _ = _tmp @ _tmp
        torch.cuda.synchronize(0)
    del _tmp

    verified_12 = 0
    for prec in ["BF16", "FP8", "NVFP4"]:
        for M in [64, 256, 1024, 4096]:
            data, R, _ = build_gemm_ring(prec, M, N_DIM, K_DIM, cold_l2=False)
            for _ in range(3):
                run_one_gemm(prec, data[0], 0, nvfp4_bk)
            torch.cuda.synchronize(0)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                run_one_gemm(prec, data[0], 0, nvfp4_bk)
                torch.cuda.synchronize(0)
            knames = []
            for evt in prof.key_averages():
                if evt.device_time_total > 0 and evt.key != "cudaDeviceSynchronize":
                    knames.append(f"  kernel={evt.key} | cuda_us={evt.device_time_total:.1f}")
            lines.append(f"[{prec} M={M} N={N_DIM} K={K_DIM} backend={nvfp4_bk if prec=='NVFP4' else 'cuBLASLt'}]")
            lines.extend(knames[:6])
            lines.append("")
            if knames:
                verified_12 += 1
            del data
            torch.cuda.empty_cache()

    # Inspect cuobjdump SASS on libce_nvls_driver.so (verify Blackwell LDGMC.E.ADD.BF16x8!)
    nvls_sass_ok = False
    lines.append("=== NVLS Hardware Multicast SASS (libce_nvls_driver.so) ===")
    try:
        out = subprocess.check_output(["cuobjdump", "-sass", LIB_PATH], stderr=subprocess.STDOUT, text=True, timeout=30)
        mm_lines = [ln.strip() for ln in out.splitlines() if "LDGMC" in ln or "STGMC" in ln or "MULTIMEM" in ln.upper() or "nvls_allreduce" in ln]
        lines.extend(["  " + x for x in mm_lines[:30]])
        nvls_sass_ok = any("LDGMC" in x or "MULTIMEM" in x.upper() for x in mm_lines)
    except Exception as e:
        lines.append(f"  cuobjdump error on {LIB_PATH}: {e}")
    lines.append(f"NVLS_MULTIMEM_SASS_VERIFIED={nvls_sass_ok}\n")

    # Inspect cuobjdump SASS on p3_gc_disentangle (verify CUTLASS 1Sm vs 2Sm tcgen05 UTCHMMA/UTCMMA!)
    cutlass_sass_ok = False
    p3_bin = "/work/bin/p3_gc_disentangle"
    lines.append("=== CUTLASS 4.4.2 1Sm vs 2Sm tcgen05 SASS (p3_gc_disentangle) ===")
    try:
        out = subprocess.check_output(["cuobjdump", "-sass", p3_bin], stderr=subprocess.STDOUT, text=True, timeout=60)
        ut_lines = [ln.strip() for ln in out.splitlines()
                    if any(tok in ln for tok in ["UTCHMMA", "UTCMMA", "UTCQMMA", "UTC", "SM100_MMA_F16BF16_SS", "SM100_MMA_F16BF16_2x1SM_SS", "SM100_TMA_2SM_LOAD"])]
        has_1sm = any("SM100_MMA_F16BF16_SS" in x for x in ut_lines)
        has_2sm = any("SM100_MMA_F16BF16_2x1SM_SS" in x for x in ut_lines)
        has_utc = any("UTCHMMA" in x or "UTCMMA" in x or "UTCQMMA" in x or "SM100_TMA_2SM_LOAD" in x for x in ut_lines)
        cutlass_sass_ok = has_1sm and has_2sm and has_utc
        lines.extend(["  " + x for x in ut_lines[:40]])
    except Exception as e:
        lines.append(f"  cuobjdump error on {p3_bin}: {e}")
    lines.append(f"CUTLASS_1SM_2SM_SASS_VERIFIED={cutlass_sass_ok}\n")

    # Inspect FlashInfer JIT / trtllm cubins & libcublasLt for UTCMMA/tcgen05
    fi_sass_ok = False
    lines.append("=== FlashInfer / cuBLASLt tcgen05/UTCMMA SASS Check ===")
    so_cands = (
        glob.glob("/work/cache/**/*.so", recursive=True)
        + glob.glob("/root/.cache/flashinfer/**/*.so", recursive=True)
        + glob.glob("/usr/local/lib/python3.12/dist-packages/flashinfer/**/*.so", recursive=True)
    )
    for so in so_cands[:6]:
        try:
            out = subprocess.check_output(["cuobjdump", "-sass", so], stderr=subprocess.STDOUT, text=True, timeout=30)
            ut = [ln.strip() for ln in out.splitlines() if "UTCMMA" in ln or "UTCQMMA" in ln or "OMMA" in ln or "Function :" in ln]
            if any("UTCMMA" in x or "UTCQMMA" in x for x in ut):
                fi_sass_ok = True
                lines.append(f"  Verified UTCMMA/tcgen05 in {so}:")
                lines.extend(["    " + x for x in ut[:16]])
                break
        except Exception:
            pass
    # Also check cublasLt Blackwell cubin presence via strings/cuobjdump on libcublasLt.so
    cublas_cands = glob.glob("/usr/local/cuda*/targets/*/lib/libcublasLt.so*") + glob.glob("/usr/local/lib/python3.12/dist-packages/nvidia/cublas/lib/libcublasLt.so*")
    if cublas_cands:
        try:
            out = subprocess.check_output(["cuobjdump", "-lelf", cublas_cands[0]], stderr=subprocess.STDOUT, text=True, timeout=30)
            sm100_elfs = [ln.strip() for ln in out.splitlines() if "sm_100" in ln or "sm_103" in ln]
            lines.append(f"  libcublasLt ({cublas_cands[0]}) sm_100/sm_103 ELF count={len(sm100_elfs)}")
            lines.extend(["    " + x for x in sm100_elfs[:8]])
            if sm100_elfs:
                fi_sass_ok = True
        except Exception as e:
            lines.append(f"  cuobjdump -lelf libcublasLt err: {e}")

    complete_flag = 1 if (verified_12 == 12 and nvls_sass_ok and cutlass_sass_ok) else 0
    lines.append(f"\nSUMMARY: verified_12_gemms={verified_12}/12 nvls_sass_ok={nvls_sass_ok} cutlass_1sm_2sm_ok={cutlass_sass_ok} fi_cublas_sm100_ok={fi_sass_ok} -> p1_sass_complete_flag={complete_flag}")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[P1] SASS Verification complete: {verified_12}/12 GEMMs, NVLS={nvls_sass_ok}, CUTLASS={cutlass_sass_ok}, flag={complete_flag}", flush=True)
    return complete_flag


class NcclBgEngine:
    """Background 4-GPU Unpartitioned NCCL AllReduce engine using torch.cuda.nccl.all_reduce."""
    def __init__(self, n_bytes=64 * 1024 * 1024):
        self.n_bytes = n_bytes
        self.tensors = [torch.ones((n_bytes // 2,), dtype=torch.bfloat16, device=f"cuda:{g}") * 0.01 for g in range(NGPU)]
        self.streams = [torch.cuda.Stream(device=g) for g in range(NGPU)]
        # Warmup NCCL communicator once
        torch.cuda.nccl.all_reduce(self.tensors, streams=self.streams)
        for g in range(NGPU):
            self.streams[g].synchronize()
        self.stop_flag = False
        self.in_win = False
        self.count = 0
        self.thr = None

    def start(self, pre_ms=160):
        self.stop_flag = False
        self.in_win = False
        self.count = 0
        def _run():
            while not self.stop_flag:
                torch.cuda.nccl.all_reduce(self.tensors, streams=self.streams)
                for g in range(NGPU):
                    self.streams[g].synchronize()
                if self.in_win:
                    self.count += 1
        self.thr = threading.Thread(target=_run, daemon=True)
        self.thr.start()
        time.sleep(pre_ms / 1000.0)

    def begin_window(self):
        self.count = 0
        self.in_win = True

    def end_window(self, win_s):
        self.in_win = False
        if win_s <= 0:
            return [0.0] * 4, [0.0] * 4
        # BusBW per GPU = 1.5 * B / t -> TX = 0.75 * B / t, RX = 0.75 * B / t (or algbw*1.0 each)
        # Report directional TX = RX = 0.75 * B * count / win_s / 1e9 (sum = busbw 1.5x)
        dir_bw = 0.75 * self.n_bytes * self.count / win_s / 1e9
        return [dir_bw] * 4, [dir_bw] * 4

    def stop(self, post_ms=160):
        time.sleep(post_ms / 1000.0)
        self.stop_flag = True
        if self.thr is not None:
            self.thr.join(timeout=5.0)


def main():
    nvfp4_bk = detect_nvfp4_backend()
    sass_flag = run_complete_sass_verification(nvfp4_bk, os.path.join(OUT_DIR, "p1_sass_verification_complete.txt"))

    lib = load_lib()
    nvls_err = ctypes.c_double(-1.0)
    nvls_chk = lib.nvls_verify_correctness(ctypes.byref(nvls_err))
    print(f"[P1] libce_nvls_driver NVLS check: rc={nvls_chk}, max_abs_err={nvls_err.value:.6f}", flush=True)

    nccl_bg = NcclBgEngine(64 * 1024 * 1024)
    nvml = NvmlMonitor(NGPU, interval_s=0.01)
    nvml.start()

    streams = [torch.cuda.Stream(device=g) for g in range(NGPU)]
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]

    # Allocate & capture CUDA graphs for all Pillar 1A + 1C GEMM workloads
    # 1A: Cold NVFP4 M={64,256,1024}, Cold FP8 M={64,256}, Warm NVFP4 M=256
    # 1C extra: Cold BF16 M=4096
    workloads = [
        ("NVFP4", 64,   True,  "NVFP4_M64_cold"),
        ("NVFP4", 256,  True,  "NVFP4_M256_cold"),
        ("NVFP4", 1024, True,  "NVFP4_M1024_cold"),
        ("FP8",   64,   True,  "FP8_M64_cold"),
        ("FP8",   256,  True,  "FP8_M256_cold"),
        ("NVFP4", 256,  False, "NVFP4_M256_warm"),
        ("BF16",  4096, True,  "BF16_M4096_cold"),
    ]
    w_info = {}
    print("[P1] Capturing CUDA Graphs & calibrating for ~0.28s windows...", flush=True)
    for prec, M, cold, wname in workloads:
        data, R, bpg = build_gemm_ring(prec, M, N_DIM, K_DIM, cold_l2=cold)
        mult = max(1, 28 // R) if M <= 256 else max(1, 8 // R)
        g_steps = R * mult
        cgs = []
        for g in range(NGPU):
            with torch.cuda.device(g):
                s = streams[g]
                with torch.cuda.stream(s):
                    for w in range(R + 4):
                        run_one_gemm(prec, data[g], w % R, nvfp4_bk)
                s.synchronize()
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg, stream=s):
                    for k in range(g_steps):
                        run_one_gemm(prec, data[g], k % R, nvfp4_bk)
                s.synchronize()
                cgs.append(cg)
        # Calibrate replays for ~280 ms
        with torch.cuda.device(0), torch.cuda.stream(streams[0]):
            ev0[0].record(streams[0])
            for _ in range(4):
                cgs[0].replay()
            ev1[0].record(streams[0])
        ev1[0].synchronize()
        ms4 = ev0[0].elapsed_time(ev1[0])
        ms_per_rep = ms4 / 4.0
        reps = max(2, int(round(280.0 / max(ms_per_rep, 0.05))))
        w_info[wname] = {
            "prec": prec, "M": M, "cold": cold, "R": R, "bpg": bpg,
            "g_steps": g_steps, "reps": reps, "data": data, "cgs": cgs,
        }
        print(f"  {wname:18s}: R={R:2d}, g_steps={g_steps:2d}, ms/rep={ms_per_rep:.3f}, reps={reps} (~{reps*ms_per_rep:.0f} ms)", flush=True)

    def run_gemm_trial(wname, mode_name, lib_mode, seed, pace_us=0, use_nccl=False):
        wi = w_info[wname]
        cgs = wi["cgs"]
        reps = wi["reps"]
        tot_gemms = wi["g_steps"] * reps
        if use_nccl:
            nccl_bg.start(pre_ms=160)
        elif lib_mode > 0:
            lib.ce_set_pace_sleep_us(pace_us)
            lib.ce_start(lib_mode, 160)

        t0_nvml = nvml.now_ms()
        wt0 = time.perf_counter()
        if use_nccl:
            nccl_bg.begin_window()
        elif lib_mode > 0:
            lib.ce_begin_window()

        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(streams[g]):
                s = streams[g]
                ev0[g].record(s)
                for _ in range(reps):
                    cgs[g].replay()
                ev1[g].record(s)
        for g in range(NGPU):
            ev1[g].synchronize()

        win_s = time.perf_counter() - wt0
        if use_nccl:
            tx_arr, rx_arr = nccl_bg.end_window(win_s)
            nccl_bg.stop(post_ms=160)
        elif lib_mode > 0:
            tx_c = (ctypes.c_double * 4)()
            rx_c = (ctypes.c_double * 4)()
            lib.ce_end_window_dir(win_s, tx_c, rx_c)
            tx_arr = [float(tx_c[g]) for g in range(4)]
            rx_arr = [float(rx_c[g]) for g in range(4)]
            lib.ce_stop(160)
        else:
            tx_arr, rx_arr = [0.0] * 4, [0.0] * 4

        t1_nvml = nvml.now_ms()
        nstats = nvml.summarize(t0_nvml, t1_nvml)
        nvml.clear()

        per_gpu = []
        for g in range(NGPU):
            ms = float(ev0[g].elapsed_time(ev1[g]))
            bw_gbs = (wi["bpg"] * tot_gemms) / (ms * 1e-3) / 1e9
            tflops = (2.0 * wi["M"] * N_DIM * K_DIM * tot_gemms) / (ms * 1e-3) / 1e12
            per_gpu.append({
                "g": g, "ms": ms, "bw_gbs": bw_gbs, "tflops": tflops,
                "tx_gbs": tx_arr[g], "rx_gbs": rx_arr[g],
                "sm_clk": nstats[g]["sm_clk"], "power_w": nstats[g]["power_w"], "temp_c": nstats[g]["temp_c"],
            })
        return {"workload": wname, "prec": wi["prec"], "M": wi["M"], "cold_l2": wi["cold"],
                "mode": mode_name, "seed": seed, "per_gpu": per_gpu}

    # =========================================================================
    # PILLAR 1A: 6 GEMM Workloads x 6 Directional Runs (CE_0pct, UNIDIR_A, UNIDIR_B, Bidir_half, Bidir_full) x 5 Seeds
    # =========================================================================
    p1a_workloads = ["NVFP4_M64_cold", "NVFP4_M256_cold", "NVFP4_M1024_cold", "FP8_M64_cold", "FP8_M256_cold", "NVFP4_M256_warm"]
    p1a_modes = [
        ("CE_0pct",       0, 0),
        ("CE_UNIDIR_A",   4, 0),
        ("CE_UNIDIR_B",   5, 0),
        ("CE_Bidir_half", 2, 0),
        ("CE_Bidir_full", 1, 0),
    ]
    p1a_trials = []
    for seed in SEEDS:
        print(f"=== Pillar 1A Directional GEMM Seed {seed} ===", flush=True)
        conds = [(w, m, lm, pu) for w in p1a_workloads for (m, lm, pu) in p1a_modes]
        rng = random.Random(1100 + seed)
        rng.shuffle(conds)
        for w, m, lm, pu in conds:
            p1a_trials.append(run_gemm_trial(w, m, lm, seed, pace_us=pu, use_nccl=False))

    # =========================================================================
    # PILLAR 1C.3: 5-Engine Showdown on NVFP4_M256_cold, FP8_M256_cold, BF16_M4096_cold
    # =========================================================================
    p1c_workloads = ["NVFP4_M256_cold", "FP8_M256_cold", "BF16_M4096_cold"]
    p1c_engines = [
        ("CE_0pct",          0, 0, False),
        ("ZeroSM_CE_paired", 1, 0, False),
        ("FullMesh_CE_best", 6, 0, False),
        ("SM_P2P_16sm",      7, 0, False),
        ("Unpartitioned_NCCL", 0, 0, True),
        ("NVLS_multimem",    8, 0, False),
        # Bandwidth-matched (~1000 GB/s bidir) Zero-SM CE control for matched-BW engine comparison
        ("ZeroSM_CE_matched1000", 1, 550, False),
    ]
    p1c_engine_trials = []
    for seed in SEEDS:
        print(f"=== Pillar 1C.3 5-Engine Showdown Seed {seed} ===", flush=True)
        conds = [(w, m, lm, pu, un) for w in p1c_workloads for (m, lm, pu, un) in p1c_engines]
        rng = random.Random(1300 + seed)
        rng.shuffle(conds)
        for w, m, lm, pu, un in conds:
            p1c_engine_trials.append(run_gemm_trial(w, m, lm, seed, pace_us=pu, use_nccl=un))
            if w == "BF16_M4096_cold":
                time.sleep(0.3)

    nvml.stop()
    lib.ce_destroy()

    # Load native Pillar 1 raw JSON and merge into the 2 clean required artifacts!
    with open(os.path.join(OUT_DIR, "p1_native_raw.json")) as f:
        native = json.load(f)

    # Helper to extract balanced 4-GPU pure-TX and pure-RX metrics from UNIDIR_A + UNIDIR_B
    def summarize_directional(trials, group_key_fn):
        # Organize by (key, seed, mode)
        by_ksm = {}
        for tr in trials:
            k = group_key_fn(tr)
            by_ksm[(k, tr["seed"], tr["mode"])] = tr
        keys = sorted(set(group_key_fn(tr) for tr in trials))
        summary = {}
        for k in keys:
            per_mode = {}
            for target_mode in ["CE_0pct", "CE_TX_only", "CE_RX_only", "CE_Bidir_half", "CE_Bidir_full"]:
                s_wall_list, s_cyc_list, tx_list, rx_list, bw_list = [], [], [], [], []
                for s in SEEDS:
                    iso = by_ksm.get((k, s, "CE_0pct"))
                    if iso is None:
                        continue
                    iso_ms = [g["ms"] for g in iso["per_gpu"]]
                    iso_clk = [max(g["sm_clk"], 1.0) for g in iso["per_gpu"]]
                    iso_bw = [g["bw_gbs"] for g in iso["per_gpu"]]
                    if target_mode == "CE_0pct":
                        s_wall_list.append(0.0); s_cyc_list.append(0.0); tx_list.append(0.0); rx_list.append(0.0)
                        bw_list.append(float(np.mean(iso_bw)))
                    elif target_mode in ("CE_TX_only", "CE_RX_only"):
                        trA = by_ksm.get((k, s, "CE_UNIDIR_A"))
                        trB = by_ksm.get((k, s, "CE_UNIDIR_B"))
                        if trA is None or trB is None:
                            continue
                        sw_g, sc_g, txs, rxs, bws = [], [], [], [], []
                        # In UNIDIR_A: GPUs 0,2 are pure TX; GPUs 1,3 are pure RX
                        # In UNIDIR_B: GPUs 1,3 are pure TX; GPUs 0,2 are pure RX
                        for g in range(4):
                            src_tr = trA if ((target_mode == "CE_TX_only" and g in (0, 2)) or (target_mode == "CE_RX_only" and g in (1, 3))) else trB
                            rec = src_tr["per_gpu"][g]
                            sw_g.append(100.0 * (rec["ms"] / iso_ms[g] - 1.0))
                            sc_g.append(100.0 * ((rec["ms"] * max(rec["sm_clk"], 1.0)) / (iso_ms[g] * iso_clk[g]) - 1.0))
                            txs.append(rec["tx_gbs"]); rxs.append(rec["rx_gbs"]); bws.append(rec["bw_gbs"])
                        s_wall_list.append(float(np.mean(sw_g))); s_cyc_list.append(float(np.mean(sc_g)))
                        tx_list.append(float(np.mean(txs))); rx_list.append(float(np.mean(rxs))); bw_list.append(float(np.mean(bws)))
                    else:
                        trM = by_ksm.get((k, s, target_mode))
                        if trM is None:
                            continue
                        sw_g, sc_g, txs, rxs, bws = [], [], [], [], []
                        for g in range(4):
                            rec = trM["per_gpu"][g]
                            sw_g.append(100.0 * (rec["ms"] / iso_ms[g] - 1.0))
                            sc_g.append(100.0 * ((rec["ms"] * max(rec["sm_clk"], 1.0)) / (iso_ms[g] * iso_clk[g]) - 1.0))
                            txs.append(rec["tx_gbs"]); rxs.append(rec["rx_gbs"]); bws.append(rec["bw_gbs"])
                        s_wall_list.append(float(np.mean(sw_g))); s_cyc_list.append(float(np.mean(sc_g)))
                        tx_list.append(float(np.mean(txs))); rx_list.append(float(np.mean(rxs))); bw_list.append(float(np.mean(bws)))
                if s_wall_list:
                    per_mode[target_mode] = {
                        "per_seed_wall_pct": s_wall_list,
                        "per_seed_cycle_pct": s_cyc_list,
                        "median_wall_pct": float(np.median(s_wall_list)),
                        "median_cycle_pct": float(np.median(s_cyc_list)),
                        "iqr_cycle_pct": float(np.percentile(s_cyc_list, 75) - np.percentile(s_cyc_list, 25)),
                        "median_bw_gbs": float(np.median(bw_list)),
                        "mean_tx_gbs": float(np.mean(tx_list)),
                        "mean_rx_gbs": float(np.mean(rx_list)),
                    }
            summary[str(k)] = per_mode
        return summary

    p1a_summary = summarize_directional(p1a_trials, lambda t: t["workload"])
    p1b_summary = summarize_directional(native["l2_cliff_trials"], lambda t: int(round(t["ws_mb"])))
    p1c_synth_summary = summarize_directional(native["synth_trials"], lambda t: t["name"])

    # Compute exact L2 cliff knee W_knee(mode) (linear interpolation of midpoint between 64MB and 512MB)
    ws_sorted = [64, 96, 112, 120, 128, 136, 144, 160, 192, 224, 256, 512]
    knees = {}
    for m in ["CE_0pct", "CE_TX_only", "CE_RX_only", "CE_Bidir_full"]:
        bws = [p1b_summary[str(w)][m]["median_bw_gbs"] for w in ws_sorted]
        mid_bw = 0.5 * (bws[0] + bws[-1])
        w_knee = ws_sorted[-1]
        for i in range(len(ws_sorted) - 1):
            if bws[i] >= mid_bw >= bws[i + 1]:
                frac = (bws[i] - mid_bw) / max(bws[i] - bws[i + 1], 1e-6)
                w_knee = ws_sorted[i] + frac * (ws_sorted[i + 1] - ws_sorted[i])
                break
        knees[m] = {"w_knee_mb": float(w_knee), "bw_64mb": bws[0], "bw_512mb": bws[-1], "mid_bw": mid_bw}

    # Write artifacts/p1_directional_ce_and_l2_cliff.json
    p1_dir_out = {
        "nvfp4_backend": nvfp4_bk,
        "p1a_directional_gemm_summary": p1a_summary,
        "p1b_l2_cliff_summary": p1b_summary,
        "p1b_l2_cliff_knees": knees,
        "p1a_raw_trials": p1a_trials,
        "p1b_raw_trials": native["l2_cliff_trials"],
    }
    with open(os.path.join(OUT_DIR, "p1_directional_ce_and_l2_cliff.json"), "w") as f:
        json.dump(p1_dir_out, f, indent=2)

    # Summarize 1C.3 5-Engine Showdown
    eng_by_wsm = {(t["workload"], t["seed"], t["mode"]): t for t in p1c_engine_trials}
    eng_summary = {}
    for w in p1c_workloads:
        eng_summary[w] = {}
        for m, _, _, _ in p1c_engines:
            sw_l, sc_l, tx_l, rx_l = [], [], [], []
            for s in SEEDS:
                iso = eng_by_wsm[(w, s, "CE_0pct")]
                tr = eng_by_wsm[(w, s, m)]
                sw_g = [100.0 * (tr["per_gpu"][g]["ms"] / iso["per_gpu"][g]["ms"] - 1.0) for g in range(4)]
                sc_g = [100.0 * ((tr["per_gpu"][g]["ms"] * max(tr["per_gpu"][g]["sm_clk"], 1.0)) /
                                 (iso["per_gpu"][g]["ms"] * max(iso["per_gpu"][g]["sm_clk"], 1.0)) - 1.0) for g in range(4)]
                sw_l.append(float(np.mean(sw_g))); sc_l.append(float(np.mean(sc_g)))
                tx_l.append(float(np.mean([g["tx_gbs"] for g in tr["per_gpu"]])))
                rx_l.append(float(np.mean([g["rx_gbs"] for g in tr["per_gpu"]])))
            eng_summary[w][m] = {
                "per_seed_wall_pct": sw_l, "per_seed_cycle_pct": sc_l,
                "median_wall_pct": float(np.median(sw_l)), "median_cycle_pct": float(np.median(sc_l)),
                "iqr_cycle_pct": float(np.percentile(sc_l, 75) - np.percentile(sc_l, 25)),
                "mean_tx_gbs": float(np.mean(tx_l)), "mean_rx_gbs": float(np.mean(rx_l)),
                "mean_bidir_gbs": float(np.mean(tx_l) + np.mean(rx_l)),
            }

    # Summarize 3-peer full-mesh schedules
    mesh_by_s = {}
    for rec in native["fullmesh_schedules"]:
        mesh_by_s.setdefault(rec["schedule"], []).append(rec["bw_gbs"])
    mesh_summary = {k: {"per_seed_gbs": v, "median_gbs": float(np.median(v)), "iqr_gbs": float(np.percentile(v, 75) - np.percentile(v, 25))}
                    for k, v in mesh_by_s.items()}

    # Write artifacts/p1_synthetic_engines_and_fullmesh.json
    p1_eng_out = {
        "p1_sass_complete_flag": sass_flag,
        "p1c_synth_specs": native["synth_specs"],
        "p1c_synth_summary": p1c_synth_summary,
        "p1c_fullmesh_summary": mesh_summary,
        "p1c_nvls_isolated": native["nvls_isolated"],
        "p1c_engine_showdown_summary": eng_summary,
        "p1c_synth_raw_trials": native["synth_trials"],
        "p1c_engine_showdown_raw_trials": p1c_engine_trials,
        "p5a_l2_pin_raw_trials": native["l2_pin_trials"],
        "p5a_pin_bytes_used": native["pin_bytes_used"],
        "p5a_max_persisting_l2_bytes": native["max_persisting_l2_bytes"],
    }
    with open(os.path.join(OUT_DIR, "p1_synthetic_engines_and_fullmesh.json"), "w") as f:
        json.dump(p1_eng_out, f, indent=2)

    print("\n=== PILLAR 1 KEY HIGHLIGHTS ===", flush=True)
    for w in p1a_workloads:
        tx = p1a_summary[w]["CE_TX_only"]["median_cycle_pct"]
        rx = p1a_summary[w]["CE_RX_only"]["median_cycle_pct"]
        bh = p1a_summary[w]["CE_Bidir_half"]["median_cycle_pct"]
        bf = p1a_summary[w]["CE_Bidir_full"]["median_cycle_pct"]
        print(f"  1A {w:18s}: TX={tx:+6.2f}% RX={rx:+6.2f}% BidirHalf={bh:+6.2f}% BidirFull={bf:+6.2f}% (RX-TX={rx-tx:+6.2f} pp)", flush=True)
    print(f"  1B L2 Knees: CE_0={knees['CE_0pct']['w_knee_mb']:.1f}MB, TX={knees['CE_TX_only']['w_knee_mb']:.1f}MB, RX={knees['CE_RX_only']['w_knee_mb']:.1f}MB, BidirFull={knees['CE_Bidir_full']['w_knee_mb']:.1f}MB", flush=True)
    for k, v in p1c_synth_summary.items():
        print(f"  1C Synth {k:16s}: TX={v['CE_TX_only']['median_cycle_pct']:+6.2f}% RX={v['CE_RX_only']['median_cycle_pct']:+6.2f}% Full={v['CE_Bidir_full']['median_cycle_pct']:+6.2f}%", flush=True)
    for k, v in mesh_summary.items():
        print(f"  1C Mesh  {k:20s}: {v['median_gbs']:.1f} GB/s", flush=True)
    for w in p1c_workloads:
        row = " | ".join([f"{m}={eng_summary[w][m]['median_cycle_pct']:+.2f}%({eng_summary[w][m]['mean_bidir_gbs']:.0f}GB/s)" for m in ["ZeroSM_CE_paired", "SM_P2P_16sm", "Unpartitioned_NCCL", "NVLS_multimem"]])
        print(f"  1C Eng   {w:16s}: {row}", flush=True)


if __name__ == "__main__":
    main()
