#!/usr/bin/env python3
"""
Channel 1c M2_nccl_unpartitioned: 4-GPU torch.distributed NCCL AllGather overlap
against BF16, FP8, NVFP4 GEMMs (N=8192, K=8192, M in {64, 256, 1024, 4096}, cold-L2 rotated weights).
Launch via: torchrun --nproc_per_node=4 ch12_nccl_overlap.py artifacts
"""
import os
import sys
import json
import time
import math
import random
import threading
import numpy as np
import torch
import torch.distributed as dist
import flashinfer
import pynvml

os.environ.setdefault("OMP_NUM_THREADS", "4")
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "artifacts"
N_DIM = 8192
K_DIM = 8192
M_LIST = [64, 256, 1024, 4096]
SEEDS = [0, 1, 2, 3, 4]


class RankNvml:
    def __init__(self, gpu_id, interval_s=0.01):
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        self.interval_s = interval_s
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
            t = self.now_ms()
            sm = pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_SM)
            pw = pynvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0
            tc = pynvml.nvmlDeviceGetTemperature(self.h, pynvml.NVML_TEMPERATURE_GPU)
            with self.lock:
                self.samples.append((t, sm, pw, tc))
            time.sleep(self.interval_s)

    def clear(self):
        with self.lock:
            self.samples.clear()

    def summarize(self, t0_ms, t1_ms):
        with self.lock:
            rows = [r for r in self.samples if t0_ms <= r[0] <= t1_ms]
        if not rows:
            return 0.0, 0.0, 0.0
        return (float(np.mean([r[1] for r in rows])),
                float(np.mean([r[2] for r in rows])),
                float(np.mean([r[3] for r in rows])))

    def stop(self):
        self.running = False
        if self.thr is not None:
            self.thr.join(timeout=2.0)
        pynvml.nvmlShutdown()


def detect_nvfp4_backend(dev):
    A_bf = torch.randn((256, 8192), dtype=torch.bfloat16, device=dev) * 0.05
    B_bf = torch.randn((8192, 8192), dtype=torch.bfloat16, device=dev) * 0.05
    gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
    A_q, A_sf = flashinfer.fp4_quantize(A_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
    B_q, B_sf = flashinfer.fp4_quantize(B_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
    alpha = torch.tensor(1.0, dtype=torch.float32, device=dev)
    C = torch.empty((256, 8192), dtype=torch.bfloat16, device=dev)
    for bk in ["trtllm", "cutlass", "cute-dsl", "cudnn"]:
        for tb in [True, False]:
            try:
                b_arg = B_q.t() if tb else B_q
                bsf_arg = B_sf.t() if tb else B_sf
                flashinfer.mm_fp4(A_q, b_arg, A_sf, bsf_arg, alpha=alpha, out_dtype=torch.bfloat16, out=C, backend=bk, use_nvfp4=True)
                torch.cuda.synchronize(dev)
                return bk, tb
            except Exception:
                pass
    raise RuntimeError("No NVFP4 backend succeeded")


def build_local_ring(prec, M, dev, cold_l2=True):
    R = {"BF16": 4, "FP8": 8, "NVFP4": 14}[prec] if cold_l2 else 1
    if prec == "BF16":
        A = torch.randn((M, K_DIM), dtype=torch.bfloat16, device=dev) * 0.02
        Bs = [torch.randn((K_DIM, N_DIM), dtype=torch.bfloat16, device=dev) * 0.02 for _ in range(R)]
        C = torch.empty((M, N_DIM), dtype=torch.bfloat16, device=dev)
        bpg = (M * K_DIM + K_DIM * N_DIM + M * N_DIM) * 2
        return (A, Bs, C, None, None, None), R, bpg
    elif prec == "FP8":
        A = (torch.randn((M, K_DIM), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn)
        Bs = [(torch.randn((N_DIM, K_DIM), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn).t() for _ in range(R)]
        sa = torch.tensor(1.0, dtype=torch.float32, device=dev)
        sb = torch.tensor(1.0, dtype=torch.float32, device=dev)
        C = torch.empty((M, N_DIM), dtype=torch.bfloat16, device=dev)
        bpg = M * K_DIM + K_DIM * N_DIM + M * N_DIM * 2
        return (A, Bs, C, sa, sb, None), R, bpg
    else:
        A_bf = torch.randn((M, K_DIM), dtype=torch.bfloat16, device=dev) * 0.05
        gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
        A_q, A_sf = flashinfer.fp4_quantize(A_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
        Bs, B_sfs = [], []
        for _ in range(R):
            B_bf = torch.randn((N_DIM, K_DIM), dtype=torch.bfloat16, device=dev) * 0.05
            bq, bsf = flashinfer.fp4_quantize(B_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
            Bs.append(bq)
            B_sfs.append(bsf)
        alpha = torch.tensor(1.0, dtype=torch.float32, device=dev)
        C = torch.empty((M, N_DIM), dtype=torch.bfloat16, device=dev)
        bpg = (A_q.numel() * A_q.element_size() + A_sf.numel() * A_sf.element_size()
               + Bs[0].numel() * Bs[0].element_size() + B_sfs[0].numel() * B_sfs[0].element_size()
               + C.numel() * C.element_size())
        return (A_q, Bs, C, A_sf, B_sfs, alpha), R, bpg


def run_one(prec, item, idx, bk, tb=True):
    A, Bs, C, s1, s2, alpha = item
    if prec == "BF16":
        torch.matmul(A, Bs[idx], out=C)
    elif prec == "FP8":
        torch._scaled_mm(A, Bs[idx], scale_a=s1, scale_b=s2, out_dtype=torch.bfloat16, out=C)
    else:
        b_arg = Bs[idx].t() if tb else Bs[idx]
        bsf_arg = s2[idx].t() if tb else s2[idx]
        flashinfer.mm_fp4(A, b_arg, s1, bsf_arg, alpha=alpha, out_dtype=torch.bfloat16, out=C, backend=bk, use_nvfp4=True)


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 4
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")

    nvfp4_bk, nvfp4_tb = detect_nvfp4_backend(dev)
    nvml = RankNvml(rank, interval_s=0.01)
    nvml.start()

    comp_stream = torch.cuda.Stream(device=dev)
    nccl_stream = torch.cuda.Stream(device=dev)

    # 512 MB per-rank input -> 2 GiB AllGather output (each GPU sends 1.5 GB & receives 1.5 GB -> 3.0 GB bidir per call!)
    ag_in = torch.ones((256 * 1024 * 1024,), dtype=torch.bfloat16, device=dev)  # 512 MB
    ag_out = torch.empty((4 * 256 * 1024 * 1024,), dtype=torch.bfloat16, device=dev)  # 2 GiB
    bidir_bytes_per_ag = 2.0 * (3.0 / 4.0) * (ag_out.numel() * ag_out.element_size())  # 3.0 GB per GPU

    # Warmup NCCL
    with torch.cuda.stream(nccl_stream):
        for _ in range(3):
            dist.all_gather_into_tensor(ag_out, ag_in)
    nccl_stream.synchronize()
    dist.barrier()

    # Measure isolated NCCL AllGather peak bidirectional rate
    t0 = time.perf_counter()
    with torch.cuda.stream(nccl_stream):
        for _ in range(20):
            dist.all_gather_into_tensor(ag_out, ag_in)
    nccl_stream.synchronize()
    dt_nccl = time.perf_counter() - t0
    nccl_iso_bidir_gbs = (20 * bidir_bytes_per_ag) / dt_nccl / 1e9
    if rank == 0:
        print(f"Isolated 4-GPU NCCL AllGather bidir per GPU: {nccl_iso_bidir_gbs:.1f} GB/s ({dt_nccl/20*1e3:.3f} ms/call)", flush=True)

    # Load cal_iters from ch12_gemm_overlap_ce.json if available so iteration counts match exactly!
    ce_json_path = os.path.join(OUT_DIR, "ch12_gemm_overlap_ce.json")
    ce_iters = {}
    if os.path.exists(ce_json_path):
        with open(ce_json_path) as f:
            cj = json.load(f)
        for tr in cj["trials"]:
            ce_iters[(tr["precision"], tr["M"], tr["cold_l2"])] = tr["iters"]

    gemm_configs = [(p, M, True) for p in ["BF16", "FP8", "NVFP4"] for M in M_LIST]
    gemm_configs.append(("NVFP4", 256, False))

    rings = {}
    graphs = {}
    graph_gemms = {}
    for cfg in gemm_configs:
        prec, M, cold = cfg
        item, R, bpg = build_local_ring(prec, M, dev, cold_l2=cold)
        rings[cfg] = (item, R, bpg)
        mult = max(1, (32 // R)) if M <= 256 else max(1, (8 // R))
        g_steps = R * mult
        graph_gemms[cfg] = g_steps
        with torch.cuda.stream(comp_stream):
            for w in range(R + 4):
                run_one(prec, item, w % R, nvfp4_bk, nvfp4_tb)
        comp_stream.synchronize()
        try:
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, stream=comp_stream):
                for st_i in range(g_steps):
                    run_one(prec, item, st_i % R, nvfp4_bk, nvfp4_tb)
            comp_stream.synchronize()
            graphs[cfg] = gr
        except Exception:
            graphs[cfg] = None

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    # Determine number of NCCL calls to span compute + 250ms pre/post nesting
    nccl_ms_per_call = (dt_nccl / 20.0) * 1000.0

    local_records = []
    for seed in SEEDS:
        order = list(range(len(gemm_configs)))
        random.Random(2500 + seed).shuffle(order)
        if rank == 0:
            print(f"=== Channel 1c NCCL Seed {seed} ===", flush=True)
        for idx in order:
            prec, M, cold = gemm_configs[idx]
            cfg = (prec, M, cold)
            item, R, bpg = rings[cfg]
            g_steps = graph_gemms[cfg]
            target_iters = ce_iters.get(cfg, 80)
            reps = max(2, int(math.ceil(target_iters / g_steps)))
            iters = reps * g_steps
            gr = graphs[cfg]

            # Warmup GEMM
            with torch.cuda.stream(comp_stream):
                if gr is not None:
                    for _ in range(2):
                        gr.replay()
                else:
                    for w in range(10):
                        run_one(prec, item, w % R, nvfp4_bk, nvfp4_tb)
            comp_stream.synchronize()
            dist.barrier()

            # Safe shallow NCCL queue: ~250ms pre (~90 calls) + ~1000ms mid (~340 calls -> capped at 280 for zero proxy stall)
            pre_calls = min(80, max(15, int(math.ceil(220.0 / max(nccl_ms_per_call, 1.0)))))
            mid_calls = min(280, max(60, int(math.ceil(1100.0 / max(nccl_ms_per_call, 1.0)))))
            ev_nccl_pre = torch.cuda.Event()
            ev_nccl_end = torch.cuda.Event(enable_timing=True)
            ev_nccl_start = torch.cuda.Event(enable_timing=True)

            dist.barrier()
            t_nvml_0 = nvml.now_ms()
            # Enqueue pre_calls, then immediately queue compute waiting on ev_nccl_pre, then enqueue mid_calls!
            with torch.cuda.stream(nccl_stream):
                ev_nccl_start.record(nccl_stream)
                for _ in range(pre_calls):
                    dist.all_gather_into_tensor(ag_out, ag_in)
                ev_nccl_pre.record(nccl_stream)

            comp_stream.wait_event(ev_nccl_pre)
            with torch.cuda.stream(comp_stream):
                ev0.record(comp_stream)
                if gr is not None:
                    for _ in range(reps):
                        gr.replay()
                else:
                    for it in range(iters):
                        run_one(prec, item, it % R, nvfp4_bk, nvfp4_tb)
                ev1.record(comp_stream)

            with torch.cuda.stream(nccl_stream):
                for _ in range(mid_calls):
                    dist.all_gather_into_tensor(ag_out, ag_in)
                ev_nccl_end.record(nccl_stream)

            ev1.synchronize()
            t_nvml_1 = nvml.now_ms()
            ev_nccl_end.synchronize()
            el_s = ev0.elapsed_time(ev1) / 1000.0
            nccl_total_s = ev_nccl_start.elapsed_time(ev_nccl_end) / 1000.0
            nvl_gbs = ((pre_calls + mid_calls) * bidir_bytes_per_ag) / nccl_total_s / 1e9
            sm_clk, pwr_w, temp_c = nvml.summarize(t_nvml_0, t_nvml_1)
            tflops = (2.0 * M * N_DIM * K_DIM * iters) / el_s / 1e12
            comp_bw = (bpg * iters) / el_s / 1e9

            local_records.append({
                "seed": seed, "rank": rank, "precision": prec, "M": M, "N": N_DIM, "K": K_DIM,
                "cold_l2": cold, "comm_mode": "M2_nccl_unpartitioned", "iters": iters,
                "bytes_per_gemm": bpg, "elapsed_s": el_s, "tflops": tflops,
                "comp_bw_gbs": comp_bw, "nvl_bw_gbs": nvl_gbs,
                "sm_clock_mhz": sm_clk, "power_w": pwr_w, "temp_c": temp_c,
                "nccl_span_s": nccl_total_s,
            })
            nvml.clear()
            dist.barrier()
            time.sleep(0.5)

    gathered = [None] * world
    dist.all_gather_object(gathered, local_records)
    if rank == 0:
        # Regroup by trial index across ranks 0..3
        n_trials = len(gathered[0])
        merged = []
        for i in range(n_trials):
            r0 = gathered[0][i]
            merged.append({
                "seed": r0["seed"],
                "precision": r0["precision"],
                "M": r0["M"], "N": N_DIM, "K": K_DIM,
                "cold_l2": r0["cold_l2"],
                "comm_mode": "M2_nccl_unpartitioned",
                "iters": r0["iters"],
                "bytes_per_gemm": r0["bytes_per_gemm"],
                "elapsed_s": [gathered[g][i]["elapsed_s"] for g in range(4)],
                "tflops": [gathered[g][i]["tflops"] for g in range(4)],
                "comp_bw_gbs": [gathered[g][i]["comp_bw_gbs"] for g in range(4)],
                "nvl_bw_gbs": [gathered[g][i]["nvl_bw_gbs"] for g in range(4)],
                "sm_clock_mhz": [gathered[g][i]["sm_clock_mhz"] for g in range(4)],
                "power_w": [gathered[g][i]["power_w"] for g in range(4)],
                "temp_c": [gathered[g][i]["temp_c"] for g in range(4)],
            })
        with open(os.path.join(OUT_DIR, "ch12_gemm_overlap_nccl.json"), "w") as f:
            json.dump({"nccl_iso_bidir_gbs": nccl_iso_bidir_gbs, "trials": merged}, f, indent=2)
        print(f"Saved {len(merged)} Channel 1c NCCL trials.", flush=True)

    nvml.stop()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
