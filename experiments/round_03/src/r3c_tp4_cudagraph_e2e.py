#!/usr/bin/env python3
"""
Round 03 — Experiment R3-C (AC1 / R-M01):
CUDA-Graph-Captured 4-GPU TP=4 Llama-3-70B Decoder Layer End-to-End Validation.

Eliminates Round 02's 4.4-7.8 ms eager Python host-dispatch floor completely by
capturing the entire 4-GPU 2-microbatch pipelined TP=4 decoder layer (across a
>=512 MiB cold-L2 multi-layer weight ring!) into 4 simultaneous per-GPU CUDA Graphs
for ALL 6 systems on 100% equal footing:
  1. Sequential            (captured compute + captured NCCL AllReduce strictly serialized)
  2. Unpartitioned-NCCL    (captured 2-mb pipelined compute + NCCL AllReduce overlap)
  3. Static-GreenContext   (captured 2-mb pipelined 136-SM compute + 16-SM P2P AllReduce)
  4. Naive-ZeroSM-CE       (captured 2-mb pipelined compute + Zero-SM CE Ring AllReduce)
  5. NVLS-Overlap          (captured 2-mb pipelined compute + CUDA 13.2 NVLS Multicast AllReduce)
  6. C4-Aware              (frozen C4-Roofline v2 O(1) static graph selector + L2Pin/PACE-CE)

Features:
  - GPU-side CUDA Event timing across >=20 graph replays per trial after warmup
  - FP64/FP32 exact numerical parity check (cosine_sim strictly <= 1.000000 and >= 0.996,
    plus max_abs_err, max_rel_err, mean_rel_err) on the EXACT captured graphs before timing
  - Isolated CUDA-Graph compute timing (t_comp_iso_ms) and isolated collective timings
    (t_nccl_iso_ms, t_ce_iso_ms, t_nvls_iso_ms)
  - --pilot mode runs BF16 M=64 and BF16 M=4096 across all 6 systems (~60s) to verify
    sub-ms M=64, monotonic scaling, graph capture, and parity before the full 15-cell run!

Output:
  artifacts/r3c_tp4_cudagraph_e2e.json
"""
import os
import sys
import json
import time
import math
import ctypes
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import flashinfer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from fit_c4_roofline_v2 import predict_c4_v2
except ImportError:
    predict_c4_v2 = None

os.environ.setdefault("OMP_NUM_THREADS", "4")

NGPU = 4
SEEDS = [0, 1, 2, 3, 4]
PRECS = ["BF16", "FP8", "NVFP4"]
M_LIST = [16, 64, 256, 1024, 4096]
SYSTEMS = [
    "Sequential",
    "Unpartitioned-NCCL",
    "Static-GreenContext",
    "Naive-ZeroSM-CE",
    "NVLS-Overlap",
    "C4-Aware",
]

# Llama-3-70B TP=4 per-GPU shard dimensions
H_DIM = 8192
QKV_OUT = 2560    # 16 Q heads (2048) + 2 K heads (256) + 2 V heads (256)
O_IN = 2048
FFN_SHARD = 7168  # 28672 / 4 -> Gate+Up = 14336


def load_lib(lib_path):
    lib = ctypes.CDLL(lib_path)
    lib.ce_init.restype = ctypes.c_int
    lib.nvls_is_ready.restype = ctypes.c_int
    lib.p5_nvls_allreduce_bf16_graph.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_int,
    ]
    lib.p5_nvls_allreduce_bf16_graph.restype = ctypes.c_int
    lib.p5_ce_allreduce_bf16_graph.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_int,
    ]
    lib.p5_ce_allreduce_bf16_graph.restype = ctypes.c_int
    lib.p5_smp2p_allreduce_bf16_graph.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
    ]
    lib.p5_smp2p_allreduce_bf16_graph.restype = ctypes.c_int
    lib.p5_set_persisting_l2_size.argtypes = [ctypes.c_int, ctypes.c_size_t]
    lib.p5_set_persisting_l2_size.restype = ctypes.c_int
    lib.p5_set_stream_l2_policy.argtypes = [
        ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t,
        ctypes.c_float, ctypes.c_int, ctypes.c_int,
    ]
    lib.p5_set_stream_l2_policy.restype = ctypes.c_int
    lib.p5_reset_stream_l2_policy.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.p5_reset_stream_l2_policy.restype = ctypes.c_int
    lib.p5_create_green_ctx_streams.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.p5_create_green_ctx_streams.restype = ctypes.c_int
    lib.ce_destroy.argtypes = []
    assert lib.ce_init() == 0
    return lib


def detect_nvfp4_backend():
    for bk in ["trtllm", "cutlass"]:
        try:
            with torch.cuda.device(0):
                dev = torch.device("cuda:0")
                gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
                Aq, Asf = flashinfer.fp4_quantize(
                    torch.randn((8, 8192), dtype=torch.bfloat16, device=dev) * 0.05,
                    gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True,
                )
                Bq, Bsf = flashinfer.fp4_quantize(
                    torch.randn((2560, 8192), dtype=torch.bfloat16, device=dev) * 0.05,
                    gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True,
                )
                C = torch.empty((8, 2560), dtype=torch.bfloat16, device=dev)
                flashinfer.mm_fp4(
                    Aq, Bq.t(), Asf, Bsf.t(), alpha=gs, out_dtype=torch.bfloat16,
                    out=C, backend=bk, use_nvfp4=True,
                )
                torch.cuda.synchronize(0)
            return bk
        except Exception as e:
            print(f"[R3-C] NVFP4 backend='{bk}' failed: {e}", flush=True)
    raise RuntimeError("No NVFP4 backend worked")


def quantize_weight(W_bf, prec, dev):
    if prec == "BF16":
        return (W_bf.t().contiguous(), None, None)
    elif prec == "FP8":
        return (W_bf.to(torch.float8_e4m3fn).t(), torch.tensor(1.0, dtype=torch.float32, device=dev), None)
    else:
        gs = torch.tensor(1.0, dtype=torch.float32, device=dev)
        wq, wsf = flashinfer.fp4_quantize(W_bf, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
        return (wq, wsf, gs)


def linear_op(x_bf, w_tuple, prec, nvfp4_bk, out=None):
    w, aux1, aux2 = w_tuple
    if prec == "BF16":
        return torch.matmul(x_bf, w, out=out)
    elif prec == "FP8":
        x_q = x_bf.to(torch.float8_e4m3fn)
        return torch._scaled_mm(x_q, w, scale_a=aux1, scale_b=aux1, out_dtype=torch.bfloat16, out=out)
    else:
        xq, xsf = flashinfer.fp4_quantize(x_bf, aux2, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
        return flashinfer.mm_fp4(
            xq, w.t(), xsf, aux1.t(), alpha=aux2, out_dtype=torch.bfloat16,
            out=out, backend=nvfp4_bk, use_nvfp4=True,
        )


def rmsnorm_bf16(x, gamma, eps=1e-5):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    y = (x.float() * torch.rsqrt(var + eps)).to(torch.bfloat16)
    return y * gamma


def attention_block(qkv, kv_k, kv_v, M_mb, is_decode):
    q = qkv[:, :2048]
    if is_decode:
        q_4d = q.view(M_mb, 16, 1, 128)
        attn = F.scaled_dot_product_attention(q_4d, kv_k, kv_v, is_causal=False, enable_gqa=True)
        return attn.view(M_mb, 2048)
    else:
        k = qkv[:, 2048:2304].view(1, M_mb, 2, 128).transpose(1, 2)
        v = qkv[:, 2304:2560].view(1, M_mb, 2, 128).transpose(1, 2)
        q_4d = q.view(1, M_mb, 16, 128).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q_4d, k, v, is_causal=True, enable_gqa=True)
        return attn.transpose(1, 2).contiguous().view(M_mb, 2048)


def build_tp4_layer_ring(prec):
    """Allocate >= 512 MiB multi-layer cold-L2 weight ring across all 4 GPUs."""
    L_ring = {"BF16": 2, "FP8": 3, "NVFP4": 5}[prec]
    ring = []
    for l_idx in range(L_ring):
        layer_gpus = []
        for g in range(NGPU):
            with torch.cuda.device(g):
                dev = torch.device(f"cuda:{g}")
                gen = torch.Generator(device=dev).manual_seed(10000 + l_idx * 100 + g)
                w_qkv = quantize_weight(torch.randn((QKV_OUT, H_DIM), dtype=torch.bfloat16, device=dev, generator=gen) * 0.015, prec, dev)
                w_o   = quantize_weight(torch.randn((H_DIM, O_IN),    dtype=torch.bfloat16, device=dev, generator=gen) * 0.015, prec, dev)
                w_gu  = quantize_weight(torch.randn((FFN_SHARD * 2, H_DIM), dtype=torch.bfloat16, device=dev, generator=gen) * 0.015, prec, dev)
                w_dn  = quantize_weight(torch.randn((H_DIM, FFN_SHARD),     dtype=torch.bfloat16, device=dev, generator=gen) * 0.015, prec, dev)
                gamma = torch.ones((H_DIM,), dtype=torch.bfloat16, device=dev)
                layer_gpus.append({"w_qkv": w_qkv, "w_o": w_o, "w_gu": w_gu, "w_dn": w_dn, "gamma": gamma})
        ring.append(layer_gpus)
    return ring, L_ring


def cosine_sim_f64(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to(dtype=torch.float64, device="cpu").flatten()
    bf = b.detach().to(dtype=torch.float64, device="cpu").flatten()
    num = float(torch.dot(af, bf).item())
    den = float((torch.linalg.norm(af) * torch.linalg.norm(bf)).item())
    if den < 1e-12:
        return 1.0
    return min(1.0, max(-1.0, num / den))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="/work/artifacts")
    parser.add_argument("--lib-path", default="/work/bin/libce_nvls_driver_r3.so")
    parser.add_argument("--model-path", default="/work/artifacts/r3b_c4_roofline_v2_model.json")
    parser.add_argument("--pilot", action="store_true", help="60s pilot on BF16 M=64 and M=4096")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    lib = load_lib(args.lib_path)
    nvfp4_bk = detect_nvfp4_backend()
    print(f"[R3-C] NVLS ready={lib.nvls_is_ready()} | NVFP4 backend={nvfp4_bk} | pilot={args.pilot}", flush=True)

    c4_model = None
    if os.path.exists(args.model_path):
        with open(args.model_path) as f:
            c4_model = json.load(f)
        print(f"[R3-C] Loaded frozen C4-Roofline v2 SHA-256={c4_model.get('params_sha256','')[:16]}...", flush=True)
    else:
        print(f"[R3-C] WARNING: {args.model_path} not found (pilot fallback policy active)", flush=True)

    comp_sts = [torch.cuda.Stream(device=g) for g in range(NGPU)]
    comm_sts = [torch.cuda.Stream(device=g) for g in range(NGPU)]
    gc_comp_sts, gc_comm_sts = [], []
    gc_ok = True
    for g in range(NGPU):
        sc_ptr, sm_ptr = ctypes.c_uint64(0), ctypes.c_uint64(0)
        rc = lib.p5_create_green_ctx_streams(g, 136, 16, ctypes.byref(sc_ptr), ctypes.byref(sm_ptr))
        if rc != 0:
            gc_ok = False
            break
        gc_comp_sts.append(torch.cuda.ExternalStream(sc_ptr.value, device=f"cuda:{g}"))
        gc_comm_sts.append(torch.cuda.ExternalStream(sm_ptr.value, device=f"cuda:{g}"))
    print(f"[R3-C] Disjoint 136+16 SM Green Context ExternalStreams: ok={gc_ok}", flush=True)

    # Pre-warm NCCL communicator across all 4 GPUs
    tmp_nccl = [torch.ones((1024,), dtype=torch.bfloat16, device=f"cuda:{g}") for g in range(NGPU)]
    torch.cuda.nccl.all_reduce(tmp_nccl, streams=comm_sts)
    for g in range(NGPU):
        comm_sts[g].synchronize()
    del tmp_nccl

    # Enable persisting L2 cache budget once on all 4 GPUs (64 MiB)
    for g in range(NGPU):
        lib.p5_set_persisting_l2_size(g, 64 * 1024 * 1024)

    def do_allreduce_graph(tensors_4, dst_4, sts_4, engine, slot_idx=0, pace_chunks=1, pace_delay_ns=0):
        n_bf16 = tensors_4[0].numel()
        if engine == "nccl":
            torch.cuda.nccl.all_reduce(tensors_4, streams=sts_4)
            if dst_4 is not tensors_4:
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(sts_4[g]):
                        dst_4[g].copy_(tensors_4[g])
        elif engine == "nvls":
            ptrs = (ctypes.c_uint64 * 4)(*[t.data_ptr() for t in tensors_4])
            spts = (ctypes.c_uint64 * 4)(*[s.cuda_stream for s in sts_4])
            nb = 8 if n_bf16 <= 256 * H_DIM else 16
            rc = lib.p5_nvls_allreduce_bf16_graph(ptrs, n_bf16, spts, nb, slot_idx)
            assert rc == 0, f"nvls_allreduce_graph rc={rc}"
            if dst_4 is not tensors_4:
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(sts_4[g]):
                        dst_4[g].copy_(tensors_4[g])
        elif engine == "ce":
            ptrs = (ctypes.c_uint64 * 4)(*[t.data_ptr() for t in tensors_4])
            spts = (ctypes.c_uint64 * 4)(*[s.cuda_stream for s in sts_4])
            rc = lib.p5_ce_allreduce_bf16_graph(ptrs, n_bf16, spts, pace_chunks, pace_delay_ns)
            assert rc == 0, f"ce_allreduce_graph rc={rc}"
            if dst_4 is not tensors_4:
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(sts_4[g]):
                        dst_4[g].copy_(tensors_4[g])
        elif engine == "smp2p":
            sptrs = (ctypes.c_uint64 * 4)(*[t.data_ptr() for t in tensors_4])
            dptrs = (ctypes.c_uint64 * 4)(*[t.data_ptr() for t in dst_4])
            spts = (ctypes.c_uint64 * 4)(*[s.cuda_stream for s in sts_4])
            rc = lib.p5_smp2p_allreduce_bf16_graph(sptrs, dptrs, n_bf16, spts, 16)
            assert rc == 0, f"smp2p_allreduce_graph rc={rc}"
        else:
            raise ValueError(engine)

    # Pre-allocated local CUDA events (strictly per-GPU, safe inside per-GPU CUDA Graph fork/join!)
    ev_pool = {
        k: [torch.cuda.Event() for _ in range(NGPU)]
        for k in ["fork", "join", "o0", "ar1_0", "o1", "ar1_1", "d0", "ar2_0", "d1", "ar2_1"]
    }

    def enqueue_tp4_layer(cfg, prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, layer_w, bufs, c_sts, m_sts):
        """Enqueue 1 full 4-GPU TP=4 decoder layer onto c_sts / m_sts (100% CUDA-Graph-capturable)."""
        M_mb = M // 2
        is_decode = (M <= 256)
        eng = cfg["engine"]
        overlap = cfg["overlap"]
        phase_shift = cfg.get("phase_shift", False)
        pace_c = cfg.get("pace_c", 1)
        pace_ns = cfg.get("pace_ns", 0)
        comp_only = cfg.get("comp_only", False)

        def run_attn_mb(g, x_in, kk, kv, o_out):
            w = layer_w[g]
            h = rmsnorm_bf16(x_in, w["gamma"])
            qkv = linear_op(h, w["w_qkv"], prec, nvfp4_bk)
            at = attention_block(qkv, kk, kv, M_mb, is_decode)
            linear_op(at, w["w_o"], prec, nvfp4_bk, out=o_out)

        def run_mlp_mb(g, x_res, o_ar, d_out, h1_out):
            w = layer_w[g]
            torch.add(x_res, o_ar, out=h1_out)
            hn = rmsnorm_bf16(h1_out, w["gamma"])
            gu = linear_op(hn, w["w_gu"], prec, nvfp4_bk)
            gate, up = gu.chunk(2, dim=-1)
            act = F.silu(gate) * up
            linear_op(act, w["w_dn"], prec, nvfp4_bk, out=d_out)

        o0, o1 = bufs["o0"], bufs["o1"]
        o0_ar = bufs["o0_ar"] if eng == "smp2p" else o0
        o1_ar = bufs["o1_ar"] if eng == "smp2p" else o1
        d0, d1 = bufs["d0"], bufs["d1"]
        d0_ar = bufs["d0_ar"] if eng == "smp2p" else d0
        d1_ar = bufs["d1_ar"] if eng == "smp2p" else d1
        h1_0, h1_1 = bufs["h1_0"], bufs["h1_1"]
        out0, out1 = bufs["out0"], bufs["out1"]

        # 1. Attention mb0
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                run_attn_mb(g, x0_in[g], kv_k0[g], kv_v0[g], o0[g])
                if not comp_only:
                    ev_pool["o0"][g].record(c_sts[g])

        if comp_only:
            # Pure isolated compute (no collectives at all)
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    run_attn_mb(g, x1_in[g], kv_k1[g], kv_v1[g], o1[g])
                    run_mlp_mb(g, x0_in[g], o0[g], d0[g], h1_0[g])
                    run_mlp_mb(g, x1_in[g], o1[g], d1[g], h1_1[g])
                    torch.add(h1_0[g], d0[g], out=out0[g])
                    torch.add(h1_1[g], d1[g], out=out1[g])
            return

        if not overlap:
            # Strictly Sequential: Attn(mb0) -> AR1(mb0) -> Attn(mb1) -> AR1(mb1) -> MLP(mb0) -> AR2(mb0) -> MLP(mb1) -> AR2(mb1)
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                    m_sts[g].wait_event(ev_pool["o0"][g])
            do_allreduce_graph(o0, o0_ar, m_sts, eng, slot_idx=0, pace_chunks=pace_c, pace_delay_ns=pace_ns)
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                    ev_pool["ar1_0"][g].record(m_sts[g])
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    c_sts[g].wait_event(ev_pool["ar1_0"][g])
                    run_attn_mb(g, x1_in[g], kv_k1[g], kv_v1[g], o1[g])
                    ev_pool["o1"][g].record(c_sts[g])
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                    m_sts[g].wait_event(ev_pool["o1"][g])
            do_allreduce_graph(o1, o1_ar, m_sts, eng, slot_idx=1, pace_chunks=pace_c, pace_delay_ns=pace_ns)
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                    ev_pool["ar1_1"][g].record(m_sts[g])
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    c_sts[g].wait_event(ev_pool["ar1_1"][g])
                    run_mlp_mb(g, x0_in[g], o0_ar[g], d0[g], h1_0[g])
                    ev_pool["d0"][g].record(c_sts[g])
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                    m_sts[g].wait_event(ev_pool["d0"][g])
            do_allreduce_graph(d0, d0_ar, m_sts, eng, slot_idx=2, pace_chunks=pace_c, pace_delay_ns=pace_ns)
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                    ev_pool["ar2_0"][g].record(m_sts[g])
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    c_sts[g].wait_event(ev_pool["ar2_0"][g])
                    run_mlp_mb(g, x1_in[g], o1_ar[g], d1[g], h1_1[g])
                    ev_pool["d1"][g].record(c_sts[g])
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                    m_sts[g].wait_event(ev_pool["d1"][g])
            do_allreduce_graph(d1, d1_ar, m_sts, eng, slot_idx=3, pace_chunks=pace_c, pace_delay_ns=pace_ns)
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                    ev_pool["ar2_1"][g].record(m_sts[g])
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    c_sts[g].wait_event(ev_pool["ar2_1"][g])
                    torch.add(h1_0[g], d0_ar[g], out=out0[g])
                    torch.add(h1_1[g], d1_ar[g], out=out1[g])
            return

        # 2-Microbatch Pipelined Overlap!
        # AR1(mb0) || Attn(mb1)
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                m_sts[g].wait_event(ev_pool["o0"][g])
        do_allreduce_graph(o0, o0_ar, m_sts, eng, slot_idx=0, pace_chunks=pace_c, pace_delay_ns=pace_ns)
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                ev_pool["ar1_0"][g].record(m_sts[g])

        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                run_attn_mb(g, x1_in[g], kv_k1[g], kv_v1[g], o1[g])
                ev_pool["o1"][g].record(c_sts[g])

        # AR1(mb1) || MLP(mb0)
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                m_sts[g].wait_event(ev_pool["o1"][g])
        do_allreduce_graph(o1, o1_ar, m_sts, eng, slot_idx=1, pace_chunks=pace_c, pace_delay_ns=pace_ns)
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                ev_pool["ar1_1"][g].record(m_sts[g])

        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                c_sts[g].wait_event(ev_pool["ar1_0"][g])
                if phase_shift:
                    torch.add(x0_in[g], o0_ar[g], out=h1_0[g])
                    w = layer_w[g]
                    hn = rmsnorm_bf16(h1_0[g], w["gamma"])
                    c_sts[g].wait_event(ev_pool["ar1_1"][g])
                    gu = linear_op(hn, w["w_gu"], prec, nvfp4_bk)
                    gate, up = gu.chunk(2, dim=-1)
                    act = F.silu(gate) * up
                    linear_op(act, w["w_dn"], prec, nvfp4_bk, out=d0[g])
                else:
                    run_mlp_mb(g, x0_in[g], o0_ar[g], d0[g], h1_0[g])
                ev_pool["d0"][g].record(c_sts[g])

        # AR2(mb0) || MLP(mb1)
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                m_sts[g].wait_event(ev_pool["d0"][g])
        do_allreduce_graph(d0, d0_ar, m_sts, eng, slot_idx=2, pace_chunks=pace_c, pace_delay_ns=pace_ns)
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                ev_pool["ar2_0"][g].record(m_sts[g])

        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                c_sts[g].wait_event(ev_pool["ar1_1"][g])
                if phase_shift:
                    torch.add(x1_in[g], o1_ar[g], out=h1_1[g])
                    w = layer_w[g]
                    hn = rmsnorm_bf16(h1_1[g], w["gamma"])
                    c_sts[g].wait_event(ev_pool["ar2_0"][g])
                    gu = linear_op(hn, w["w_gu"], prec, nvfp4_bk)
                    gate, up = gu.chunk(2, dim=-1)
                    act = F.silu(gate) * up
                    linear_op(act, w["w_dn"], prec, nvfp4_bk, out=d1[g])
                else:
                    run_mlp_mb(g, x1_in[g], o1_ar[g], d1[g], h1_1[g])
                ev_pool["d1"][g].record(c_sts[g])

        # Tail AR2(mb1) + residual add
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                m_sts[g].wait_event(ev_pool["d1"][g])
        do_allreduce_graph(d1, d1_ar, m_sts, eng, slot_idx=3, pace_chunks=pace_c, pace_delay_ns=pace_ns)
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                ev_pool["ar2_1"][g].record(m_sts[g])
            with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                c_sts[g].wait_event(ev_pool["ar2_0"][g])
                c_sts[g].wait_event(ev_pool["ar2_1"][g])
                torch.add(h1_0[g], d0_ar[g], out=out0[g])
                torch.add(h1_1[g], d1_ar[g], out=out1[g])

    def capture_system_graphs(cfg, prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring, L_ring, bufs, n_layers_in_graph):
        """Capture n_layers_in_graph cold-L2 layers simultaneously on all 4 GPUs into 4 CUDA Graphs."""
        use_gc = cfg.get("use_gc", False) and gc_ok
        c_sts = gc_comp_sts if use_gc else comp_sts
        m_sts = gc_comm_sts if use_gc else comm_sts
        l2_pin = cfg.get("l2_pin", False)

        # Apply L2 persistence policy on streams BEFORE capture if enabled
        if l2_pin:
            for g in range(NGPU):
                act_bytes = min(64 * 1024 * 1024, max(x0_in[g].numel() * 2 * 4, 4 * 1024 * 1024))
                lib.p5_set_stream_l2_policy(g, c_sts[g].cuda_stream, x0_in[g].data_ptr(), act_bytes, 1.0, 2, 0)
                lib.p5_set_stream_l2_policy(g, m_sts[g].cuda_stream, bufs["o0"][g].data_ptr(), bufs["o0"][g].numel() * 2, 1.0, 1, 1)

        # Eager warmup (3 iterations) so all cuBLASLt/FlashInfer/NCCL workspaces are initialized
        for w in range(3):
            enqueue_tp4_layer(cfg, prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring[w % L_ring], bufs, c_sts, m_sts)
        for g in range(NGPU):
            torch.cuda.synchronize(g)

        # Simultaneous 4-GPU CUDA Graph capture!
        cgs = [torch.cuda.CUDAGraph() for _ in range(NGPU)]
        pools = []
        for g in range(NGPU):
            with torch.cuda.device(g):
                pools.append(torch.cuda.graph_pool_handle())

        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                cgs[g].capture_begin(pool=pools[g], capture_error_mode="relaxed")
                ev_pool["fork"][g].record(c_sts[g])
            with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                m_sts[g].wait_event(ev_pool["fork"][g])

        for step in range(n_layers_in_graph):
            enqueue_tp4_layer(cfg, prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring[step % L_ring], bufs, c_sts, m_sts)

        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(m_sts[g]):
                ev_pool["join"][g].record(m_sts[g])
            with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                c_sts[g].wait_event(ev_pool["join"][g])
                cgs[g].capture_end()

        for g in range(NGPU):
            torch.cuda.synchronize(g)

        if l2_pin:
            for g in range(NGPU):
                lib.p5_reset_stream_l2_policy(g, c_sts[g].cuda_stream)
                lib.p5_reset_stream_l2_policy(g, m_sts[g].cuda_stream)

        return cgs, c_sts

    def time_captured_graphs(cgs, c_sts, n_layers_in_graph, n_warmup=5, n_reps=25, sustained_m4096=False):
        """Time 4-GPU CUDA Graphs using GPU-side CUDA Events across all 4 GPUs."""
        for _ in range(n_warmup):
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    cgs[g].replay()
        for g in range(NGPU):
            c_sts[g].synchronize()

        ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]
        ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(NGPU)]

        if sustained_m4096:
            # 0.8s thermal ramp + 0.6s steady-state GPU-event-timed replays for TDP-clamped M=4096
            t0 = time.perf_counter()
            while (time.perf_counter() - t0) < 0.8:
                for _ in range(4):
                    for g in range(NGPU):
                        with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                            cgs[g].replay()
                for g in range(NGPU):
                    c_sts[g].synchronize()

            ss_ms = [0.0] * NGPU
            ss_reps = 0
            t1 = time.perf_counter()
            while (time.perf_counter() - t1) < 0.6 or ss_reps < 12:
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                        ev0[g].record(c_sts[g])
                for _ in range(4):
                    for g in range(NGPU):
                        with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                            cgs[g].replay()
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                        ev1[g].record(c_sts[g])
                for g in range(NGPU):
                    ev1[g].synchronize()
                    ss_ms[g] += float(ev0[g].elapsed_time(ev1[g]))
                ss_reps += 4
            # Layer latency = max across 4 GPUs (critical path of TP=4 step)
            ms_per_layer = max(ss_ms) / max(ss_reps * n_layers_in_graph, 1)
            return float(ms_per_layer)
        else:
            # Launch lockstep across all 4 GPUs per replay to prevent single-GPU pushbuffer fill deadlock!
            batch_sz = 16
            tot_ms = [0.0] * NGPU
            done = 0
            while done < n_reps:
                cur = min(batch_sz, n_reps - done)
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                        ev0[g].record(c_sts[g])
                for _ in range(cur):
                    for g in range(NGPU):
                        with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                            cgs[g].replay()
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                        ev1[g].record(c_sts[g])
                for g in range(NGPU):
                    ev1[g].synchronize()
                    tot_ms[g] += float(ev0[g].elapsed_time(ev1[g]))
                done += cur
            return float(max(tot_ms) / max(n_reps * n_layers_in_graph, 1))

    def time_iso_collective_graph(eng, buf_4, dst_4, n_ar=4, n_reps=30):
        """Capture n_ar consecutive AllReduces into 4 CUDA Graphs and measure pure GPU time (ms)."""
        sts = comm_sts
        for _ in range(3):
            do_allreduce_graph(buf_4, dst_4, sts, eng, slot_idx=0)
        for g in range(NGPU):
            sts[g].synchronize()

        cgs = [torch.cuda.CUDAGraph() for _ in range(NGPU)]
        pools = []
        for g in range(NGPU):
            with torch.cuda.device(g):
                pools.append(torch.cuda.graph_pool_handle())
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(sts[g]):
                cgs[g].capture_begin(pool=pools[g], capture_error_mode="relaxed")
        for k in range(n_ar):
            do_allreduce_graph(buf_4, dst_4, sts, eng, slot_idx=k)
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(sts[g]):
                cgs[g].capture_end()
        for g in range(NGPU):
            sts[g].synchronize()

        ms = time_captured_graphs(cgs, sts, n_layers_in_graph=1, n_warmup=5, n_reps=n_reps, sustained_m4096=False)
        del cgs
        return ms

    def choose_c4_v2_policy(prec, M, t_comp_iso_ms, t_nccl_iso_ms, t_ce_iso_ms, t_nvls_iso_ms):
        """
        Query frozen C4-Roofline v2 (O(1) static dispatch, ZERO peeking at overlapped runtimes!)
        to select the minimum-predicted-latency engine & schedule per (prec, M).
        """
        M_mb = M // 2
        # Dominant MLP GateUp GEMM (K=8192, N=14336)
        if prec == "BF16":
            d_comp = (M_mb * H_DIM + H_DIM * 14336 + M_mb * 14336) * 2
            w_mat_mib = (H_DIM * 14336 * 2) / (1024.0 * 1024.0)
        elif prec == "FP8":
            d_comp = M_mb * H_DIM + H_DIM * 14336 + M_mb * 14336 * 2
            w_mat_mib = (H_DIM * 14336 * 1) / (1024.0 * 1024.0)
        else:
            d_comp = int((M_mb * H_DIM + H_DIM * 14336) * 0.5625 + M_mb * 14336 * 2)
            w_mat_mib = (H_DIM * 14336 * 0.5625) / (1024.0 * 1024.0)

        p_iso_est = 650.0 if M <= 256 else (1150.0 if M == 1024 else 1375.0)
        f_iso_est = 2070.0 if M <= 1024 else 1900.0
        t_gemm_est = max(t_comp_iso_ms * 0.35, 0.015)

        base_obs = {
            "prec": prec, "M": M_mb, "N": 14336, "K": H_DIM,
            "D_comp_bytes": d_comp, "W_comp_mb": 512.0, "W_mat_mib": w_mat_mib,
            "t_iso_ms": t_gemm_est, "f_iso_mhz": f_iso_est, "P_iso_w": p_iso_est,
        }

        if c4_model is not None and predict_c4_v2 is not None:
            pr, co = c4_model["params"], c4_model["constants"]
            pred_ce = predict_c4_v2(dict(base_obs, B_TX_gbs=715.0, B_RX_gbs=715.0), pr, co)
            pred_nvls = predict_c4_v2(dict(base_obs, B_TX_gbs=320.0, B_RX_gbs=160.0), pr, co)
            pred_nccl = predict_c4_v2(dict(base_obs, B_TX_gbs=450.0, B_RX_gbs=450.0, S_comp=136), pr, co)
            s_ce = pred_ce["s_wall_pct"]
            s_nvls = pred_nvls["s_wall_pct"]
            s_nccl = pred_nccl["s_wall_pct"]
            f_ratio_nvls = pred_nvls["f_ratio"]
        else:
            s_ce, s_nvls, s_nccl, f_ratio_nvls = 12.0, 2.5, 8.0, 1.0

        # Predict 2-microbatch layer latency: 3/4 of comm overlaps with compute, 1/4 is exposed tail
        def pred_ovl_ms(t_comm, s_wall_pct):
            f_ovl = min(1.0, (0.75 * t_comm) / max(t_comp_iso_ms, 1e-6))
            t_comp_ovl = t_comp_iso_ms * (1.0 + f_ovl * max(0.0, s_wall_pct) / 100.0)
            return max(t_comp_ovl, 0.75 * t_comm) + 0.25 * t_comm

        t_pred_nvls_ovl = pred_ovl_ms(t_nvls_iso_ms, s_nvls)
        t_pred_ce_ovl = pred_ovl_ms(t_ce_iso_ms, s_ce)
        t_pred_nccl_ovl = pred_ovl_ms(t_nccl_iso_ms, s_nccl)
        best_seq_eng = "nvls" if t_nvls_iso_ms <= t_nccl_iso_ms else "nccl"
        t_pred_seq = t_comp_iso_ms + min(t_nvls_iso_ms, t_nccl_iso_ms)

        candidates = [
            (t_pred_nvls_ovl, {"engine": "nvls", "overlap": True, "phase_shift": False, "l2_pin": (M <= 1024), "pace_c": 1, "pace_ns": 0, "choice": "NVLS-Overlap"}),
            (t_pred_ce_ovl,   {"engine": "ce",   "overlap": True, "phase_shift": False, "l2_pin": (M <= 1024), "pace_c": 2, "pace_ns": 2000, "choice": "PACE-CE-Overlap"}),
            (t_pred_nccl_ovl, {"engine": "nccl", "overlap": True, "phase_shift": False, "l2_pin": False, "pace_c": 1, "pace_ns": 0, "choice": "Unpartitioned-NCCL"}),
            (t_pred_seq,      {"engine": best_seq_eng, "overlap": False, "phase_shift": False, "l2_pin": False, "pace_c": 1, "pace_ns": 0, "choice": f"Sequential-{best_seq_eng.upper()}"}),
        ]
        candidates.sort(key=lambda x: x[0])
        chosen = dict(candidates[0][1])
        chosen.update({
            "c4v2_pred_ce_wall_pct": float(s_ce),
            "c4v2_pred_nvls_wall_pct": float(s_nvls),
            "c4v2_pred_nccl_wall_pct": float(s_nccl),
            "t_pred_nvls_ovl_ms": float(t_pred_nvls_ovl),
            "t_pred_ce_ovl_ms": float(t_pred_ce_ovl),
            "t_pred_nccl_ovl_ms": float(t_pred_nccl_ovl),
            "t_pred_seq_ms": float(t_pred_seq),
        })
        return chosen

    def get_system_cfg(sname, c4_pol):
        if sname == "Sequential":
            return {"engine": "nccl", "overlap": False, "use_gc": False, "l2_pin": False, "pace_c": 1, "pace_ns": 0}
        elif sname == "Unpartitioned-NCCL":
            return {"engine": "nccl", "overlap": True, "use_gc": False, "l2_pin": False, "pace_c": 1, "pace_ns": 0}
        elif sname == "Static-GreenContext":
            return {"engine": "smp2p", "overlap": True, "use_gc": True, "l2_pin": False, "pace_c": 1, "pace_ns": 0}
        elif sname == "Naive-ZeroSM-CE":
            return {"engine": "ce", "overlap": True, "use_gc": False, "l2_pin": False, "pace_c": 1, "pace_ns": 0}
        elif sname == "NVLS-Overlap":
            return {"engine": "nvls", "overlap": True, "use_gc": False, "l2_pin": False, "pace_c": 1, "pace_ns": 0}
        elif sname == "C4-Aware":
            return dict(c4_pol, use_gc=False)
        elif sname == "Abl_L2Pin_only":
            return {"engine": "ce", "overlap": True, "use_gc": False, "l2_pin": True, "pace_c": 1, "pace_ns": 0}
        elif sname == "Abl_PACE_CE_only":
            return {"engine": "ce", "overlap": True, "use_gc": False, "l2_pin": False, "pace_c": 4, "pace_ns": 3000}
        elif sname == "Abl_RegimeDispatch_only":
            return dict(c4_pol, use_gc=False, l2_pin=False)
        else:
            raise ValueError(sname)

    run_precs = ["BF16"] if args.pilot else PRECS
    run_ms_map = {"BF16": [64, 4096]} if args.pilot else {p: M_LIST for p in PRECS}
    run_seeds = [0, 1] if args.pilot else SEEDS

    parity_results = []
    all_cell_results = {}
    ablation_results = {}

    for prec in run_precs:
        print(f"\n=== R3-C CUDA-Graph TP=4 Ring: {prec} ===", flush=True)
        ring, L_ring = build_tp4_layer_ring(prec)

        for M in run_ms_map[prec]:
            M_mb = M // 2
            is_decode = (M <= 256)
            n_layers_in_graph = L_ring * (2 if M <= 64 else 1)

            x0_in = [torch.randn((M_mb, H_DIM), dtype=torch.bfloat16, device=f"cuda:{g}") * 0.5 for g in range(NGPU)]
            x1_in = [torch.randn((M_mb, H_DIM), dtype=torch.bfloat16, device=f"cuda:{g}") * 0.5 for g in range(NGPU)]
            if is_decode:
                kv_k0 = [torch.randn((M_mb, 2, 2048, 128), dtype=torch.bfloat16, device=f"cuda:{g}") * 0.05 for g in range(NGPU)]
                kv_v0 = [torch.randn((M_mb, 2, 2048, 128), dtype=torch.bfloat16, device=f"cuda:{g}") * 0.05 for g in range(NGPU)]
                kv_k1 = [torch.randn((M_mb, 2, 2048, 128), dtype=torch.bfloat16, device=f"cuda:{g}") * 0.05 for g in range(NGPU)]
                kv_v1 = [torch.randn((M_mb, 2, 2048, 128), dtype=torch.bfloat16, device=f"cuda:{g}") * 0.05 for g in range(NGPU)]
            else:
                kv_k0 = kv_v0 = kv_k1 = kv_v1 = [None] * NGPU

            bufs = {
                k: [torch.empty((M_mb, H_DIM), dtype=torch.bfloat16, device=f"cuda:{g}") for g in range(NGPU)]
                for k in ["o0", "o1", "o0_ar", "o1_ar", "d0", "d1", "d0_ar", "d1_ar", "h1_0", "h1_1", "out0", "out1"]
            }

            # 1. Measure pure CUDA-Graph isolated compute & isolated collective times!
            cgs_comp, sts_comp = capture_system_graphs(
                {"engine": "nccl", "overlap": False, "comp_only": True},
                prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring, L_ring, bufs, n_layers_in_graph,
            )
            t_comp_iso = time_captured_graphs(cgs_comp, sts_comp, n_layers_in_graph, n_warmup=5, n_reps=25, sustained_m4096=False)
            del cgs_comp

            t_nccl_iso = time_iso_collective_graph("nccl", bufs["o0"], bufs["o0"])
            t_ce_iso = time_iso_collective_graph("ce", bufs["o0"], bufs["o0"])
            t_nvls_iso = time_iso_collective_graph("nvls", bufs["o0"], bufs["o0"])
            t_smp2p_iso = time_iso_collective_graph("smp2p", bufs["o0"], bufs["o0_ar"])

            c4_pol = choose_c4_v2_policy(prec, M, t_comp_iso, t_nccl_iso, t_ce_iso, t_nvls_iso)
            print(
                f"  [{prec} M={M:4d}] ISO(Graph): comp={t_comp_iso:.3f}ms | nccl={t_nccl_iso:.3f}ms | "
                f"ce={t_ce_iso:.3f}ms | nvls={t_nvls_iso:.3f}ms | smp2p={t_smp2p_iso:.3f}ms | C4->{c4_pol['choice']}",
                flush=True,
            )

            # 2. Capture ALL systems (and ablation variants on 4 ablation cells) ONCE per cell
            sys_to_run = list(SYSTEMS)
            is_abl_cell = (not args.pilot) and (
                (prec in ("BF16", "FP8", "NVFP4") and M == 256) or (prec == "BF16" and M == 4096)
            )
            if is_abl_cell:
                sys_to_run += ["Abl_L2Pin_only", "Abl_PACE_CE_only", "Abl_RegimeDispatch_only"]

            captured = {}
            for sname in sys_to_run:
                cfg = get_system_cfg(sname, c4_pol)
                if args.pilot:
                    print(f"    capturing {sname}...", flush=True)
                captured[sname] = capture_system_graphs(
                    cfg, prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring, L_ring, bufs, n_layers_in_graph
                )
                if args.pilot:
                    print(f"    captured {sname} OK!", flush=True)

            # 3. FP64/FP32 NUMERICAL PARITY VERIFICATION directly on the captured graphs!
            def replay_once_and_get_out(sname):
                cgs, c_sts = captured[sname]
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                        cgs[g].replay()
                for g in range(NGPU):
                    c_sts[g].synchronize()
                return bufs["out0"][0].detach().to(torch.float64).cpu(), bufs["out1"][0].detach().to(torch.float64).cpu()

            ref0, ref1 = replay_once_and_get_out("Sequential")
            denom = max(float(ref0.abs().max().item()), 1e-3)
            mean_denom = max(float(ref0.abs().mean().item()), 1e-3)
            cell_parity = {}
            for sname in SYSTEMS[1:]:
                a0, a1 = replay_once_and_get_out(sname)
                max_abs = max(float((a0 - ref0).abs().max().item()), float((a1 - ref1).abs().max().item()))
                max_rel = max_abs / denom
                mean_rel = max(float((a0 - ref0).abs().mean().item()), float((a1 - ref1).abs().mean().item())) / mean_denom
                cos0 = cosine_sim_f64(a0, ref0)
                cos1 = cosine_sim_f64(a1, ref1)
                min_cos = min(cos0, cos1)
                cell_parity[sname] = {
                    "max_abs_err": max_abs,
                    "max_rel_err": max_rel,
                    "mean_rel_err": mean_rel,
                    "min_cosine_sim": min_cos,
                }
                assert min_cos <= 1.0 + 1e-12 and min_cos >= 0.996, (
                    f"PARITY FAIL on {prec} M={M} {sname}: cos={min_cos}, max_abs={max_abs}, mean_rel={mean_rel}"
                )
            parity_results.append({"prec": prec, "M": M, "parity_by_system": cell_parity, "passed": True})

            # 4. Randomized 5-seed GPU-Event Timing across all captured graphs!
            n_reps_short = max(20, int(round(100.0 / max(t_comp_iso * n_layers_in_graph, 0.2))))
            n_reps_short = min(n_reps_short, 80)
            cell_ms = {sn: [] for sn in sys_to_run}

            for seed in run_seeds:
                ord_s = list(sys_to_run)
                random.Random(6000 + seed * 100 + M + hash(prec) % 31).shuffle(ord_s)
                for sname in ord_s:
                    cgs, c_sts = captured[sname]
                    ms_per = time_captured_graphs(
                        cgs, c_sts, n_layers_in_graph,
                        n_warmup=6, n_reps=n_reps_short,
                        sustained_m4096=(M == 4096),
                    )
                    cell_ms[sname].append(float(ms_per))

            cell_key = f"{prec}_M{M}"
            t_ideal = max(t_comp_iso, min(t_nvls_iso, t_nccl_iso, t_ce_iso))
            meds = {sn: float(np.median(v)) for sn, v in cell_ms.items()}
            all_cell_results[cell_key] = {
                "prec": prec, "M": M, "L_ring": L_ring, "n_layers_in_graph": n_layers_in_graph,
                "t_comp_iso_ms": float(t_comp_iso),
                "t_nccl_iso_ms": float(t_nccl_iso),
                "t_ce_iso_ms": float(t_ce_iso),
                "t_nvls_iso_ms": float(t_nvls_iso),
                "t_smp2p_iso_ms": float(t_smp2p_iso),
                "t_ideal_zero_contention_ms": float(t_ideal),
                "c4_policy": c4_pol,
                "per_seed_ms": {sn: cell_ms[sn] for sn in SYSTEMS},
                "median_ms": {sn: meds[sn] for sn in SYSTEMS},
                "speedup_c4_vs_seq": meds["Sequential"] / max(meds["C4-Aware"], 1e-6),
                "speedup_c4_vs_nccl": meds["Unpartitioned-NCCL"] / max(meds["C4-Aware"], 1e-6),
                "speedup_c4_vs_gc": meds["Static-GreenContext"] / max(meds["C4-Aware"], 1e-6),
                "speedup_c4_vs_naive_ce": meds["Naive-ZeroSM-CE"] / max(meds["C4-Aware"], 1e-6),
                "speedup_c4_vs_nvls": meds["NVLS-Overlap"] / max(meds["C4-Aware"], 1e-6),
            }
            if is_abl_cell:
                ablation_results[cell_key] = {
                    "Naive-ZeroSM-CE_ms": meds["Naive-ZeroSM-CE"],
                    "Abl_L2Pin_only_ms": meds["Abl_L2Pin_only"],
                    "Abl_PACE_CE_only_ms": meds["Abl_PACE_CE_only"],
                    "NVLS-Overlap_ms": meds["NVLS-Overlap"],
                    "Abl_RegimeDispatch_only_ms": meds["Abl_RegimeDispatch_only"],
                    "C4-Aware_ms": meds["C4-Aware"],
                    "delta_L2Pin_pct": 100.0 * (meds["Naive-ZeroSM-CE"] - meds["Abl_L2Pin_only"]) / meds["Naive-ZeroSM-CE"],
                    "delta_PACE_CE_pct": 100.0 * (meds["Naive-ZeroSM-CE"] - meds["Abl_PACE_CE_only"]) / meds["Naive-ZeroSM-CE"],
                    "delta_NVLS_pct": 100.0 * (meds["Naive-ZeroSM-CE"] - meds["NVLS-Overlap"]) / meds["Naive-ZeroSM-CE"],
                    "delta_RegimeDispatch_pct": 100.0 * (meds["Naive-ZeroSM-CE"] - meds["Abl_RegimeDispatch_only"]) / meds["Naive-ZeroSM-CE"],
                    "delta_C4_total_pct": 100.0 * (meds["Naive-ZeroSM-CE"] - meds["C4-Aware"]) / meds["Naive-ZeroSM-CE"],
                }

            print(
                f"  {cell_key:11s} [parity OK]: Seq={meds['Sequential']:.3f} NCCL={meds['Unpartitioned-NCCL']:.3f} "
                f"GC={meds['Static-GreenContext']:.3f} CE={meds['Naive-ZeroSM-CE']:.3f} "
                f"NVLS={meds['NVLS-Overlap']:.3f} C4={meds['C4-Aware']:.3f} ms | "
                f"C4/Seq={meds['Sequential']/meds['C4-Aware']:.3f}x "
                f"C4/NCCL={meds['Unpartitioned-NCCL']/meds['C4-Aware']:.3f}x "
                f"C4/CE={meds['Naive-ZeroSM-CE']/meds['C4-Aware']:.3f}x",
                flush=True,
            )

            del captured, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, bufs
            torch.cuda.empty_cache()
        del ring
        torch.cuda.empty_cache()

    lib.ce_destroy()

    # Aggregate geomean speedups across all measured cells
    def geomean(xs):
        return float(np.exp(np.mean(np.log(xs))))

    vs_seq  = [v["speedup_c4_vs_seq"] for v in all_cell_results.values()]
    vs_nccl = [v["speedup_c4_vs_nccl"] for v in all_cell_results.values()]
    vs_gc   = [v["speedup_c4_vs_gc"] for v in all_cell_results.values()]
    vs_ce   = [v["speedup_c4_vs_naive_ce"] for v in all_cell_results.values()]
    vs_nvls = [v["speedup_c4_vs_nvls"] for v in all_cell_results.values()]

    ex_ce = [max(0.0, v["median_ms"]["Naive-ZeroSM-CE"] - v["t_ideal_zero_contention_ms"]) for v in all_cell_results.values()]
    ex_c4 = [max(0.0, v["median_ms"]["C4-Aware"] - v["t_ideal_zero_contention_ms"]) for v in all_cell_results.values()]
    ex_red_pct = float(100.0 * (sum(ex_ce) - sum(ex_c4)) / max(sum(ex_ce), 1e-6))

    # Monotonicity check across M for each precision
    monotonic_check = {}
    for prec in run_precs:
        ts = [all_cell_results[f"{prec}_M{M}"]["t_comp_iso_ms"] for M in run_ms_map[prec]]
        monotonic_check[prec] = {
            "t_comp_iso_by_M_ms": {str(M): all_cell_results[f"{prec}_M{M}"]["t_comp_iso_ms"] for M in run_ms_map[prec]},
            "strictly_monotonic": all(ts[i] < ts[i + 1] for i in range(len(ts) - 1)),
        }

    out = {
        "experiment": "R3-C_tp4_cudagraph_e2e",
        "pilot_mode": bool(args.pilot),
        "cudagraph_captured_all_6_systems": True,
        "fp64_numerical_parity_verified": all(r["passed"] for r in parity_results),
        "monotonic_compute_scaling": monotonic_check,
        "summary": {
            "n_cells": len(all_cell_results),
            "n_seeds": len(run_seeds),
            "geomean_c4_vs_seq": geomean(vs_seq),
            "geomean_c4_vs_nccl": geomean(vs_nccl),
            "geomean_c4_vs_gc": geomean(vs_gc),
            "geomean_c4_vs_naive_ce": geomean(vs_ce),
            "geomean_c4_vs_nvls": geomean(vs_nvls),
            "best_c4_vs_naive_ce": float(np.max(vs_ce)),
            "worst_c4_vs_naive_ce": float(np.min(vs_ce)),
            "worst_c4_vs_seq": float(np.min(vs_seq)),
            "worst_c4_vs_nccl": float(np.min(vs_nccl)),
            "excess_interference_reduction_vs_naive_ce_pct": ex_red_pct,
        },
        "parity_checks": parity_results,
        "cells": all_cell_results,
        "ablations": ablation_results,
    }
    out_fn = "r3c_pilot_check.json" if args.pilot else "r3c_tp4_cudagraph_e2e.json"
    out_path = os.path.join(args.out_dir, out_fn)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== R3-C {'PILOT' if args.pilot else 'FULL 15-CELL'} SUMMARY ===", flush=True)
    sm = out["summary"]
    print(
        f"  Geomean C4/Seq={sm['geomean_c4_vs_seq']:.3f}x | C4/NCCL={sm['geomean_c4_vs_nccl']:.3f}x | "
        f"C4/GC={sm['geomean_c4_vs_gc']:.3f}x | C4/NaiveCE={sm['geomean_c4_vs_naive_ce']:.3f}x | "
        f"C4/NVLS={sm['geomean_c4_vs_nvls']:.3f}x | ExcessInterfRed={sm['excess_interference_reduction_vs_naive_ce_pct']:.1f}%",
        flush=True,
    )
    print(f"  Monotonic t_comp_iso: { {k: v['strictly_monotonic'] for k, v in monotonic_check.items()} }", flush=True)


if __name__ == "__main__":
    main()
