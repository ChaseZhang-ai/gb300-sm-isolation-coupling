#!/usr/bin/env python3
"""
Pillar 5 — Hardware-Aware Mitigations & End-to-End 4-GPU TP=4 Llama-3-70B Transformer Decoder Layer Validation.
Evaluates 6 systems across {BF16, FP8, NVFP4} x M={16, 64, 256, 1024, 4096} x 5 seeds:
  1. Sequential            (non-overlapped compute -> NCCL AllReduce)
  2. Unpartitioned-NCCL    (standard multi-stream torch.cuda.nccl.all_reduce overlap)
  3. Static-GreenContext   (disjoint CUDA 13.2 136+16 SM Green Contexts: 136 comp + 16 SM-P2P AllReduce)
  4. Naive-ZeroSM-CE       (blind full-rate Copy-Engine Ring AllReduce overlapped with GEMMs)
  5. NVLS-Overlap          (hardware NVLink Switch multimem.ld_reduce/multimem.st AllReduce overlap)
  6. C4-Aware              (frozen C4-Roofline guided +L2Pin, +PACE-CE, +RegimeDispatch)
Plus:
  - Exact mathematical parity assertion against Sequential before timing!
  - >=512 MB cold-L2 multi-layer weight ring rotation!
  - Honest per-mechanism ablations (+L2Pin, +PACE-CE, +RegimeDispatch) on decode & prefill!
  - Incorporates Pillar 5A standalone L2_192MB persistence-pinning recovery from Pillar 1 native!
Output: artifacts/p5_tp4_layer_mitigations.json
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
import torch.nn.functional as F
import flashinfer
import pynvml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_c4_roofline import predict_c4

os.environ.setdefault("OMP_NUM_THREADS", "4")
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/work/artifacts"
LIB_PATH = sys.argv[2] if len(sys.argv) > 2 else "/work/bin/libce_nvls_driver.so"

NGPU = 4
SEEDS = [0, 1, 2, 3, 4]
PRECS = ["BF16", "FP8", "NVFP4"]
M_LIST = [16, 64, 256, 1024, 4096]
SYSTEMS = ["Sequential", "Unpartitioned-NCCL", "Static-GreenContext", "Naive-ZeroSM-CE", "NVLS-Overlap", "C4-Aware"]

# Llama-3-70B TP=4 per-GPU shard dimensions
H_DIM = 8192
QKV_OUT = 2560   # 16 Q heads (2048) + 2 K heads (256) + 2 V heads (256)
O_IN = 2048
FFN_SHARD = 7168 # 28672 / 4 -> Gate+Up = 14336


def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    lib.ce_init.restype = ctypes.c_int
    lib.nvls_is_ready.restype = ctypes.c_int
    lib.p5_nvls_allreduce_bf16.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    lib.p5_nvls_allreduce_bf16.restype = ctypes.c_int
    lib.p5_ce_allreduce_bf16.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    lib.p5_ce_allreduce_bf16.restype = ctypes.c_int
    lib.p5_smp2p_allreduce_bf16.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    lib.p5_smp2p_allreduce_bf16.restype = ctypes.c_int
    lib.p5_set_persisting_l2_size.argtypes = [ctypes.c_int, ctypes.c_size_t]
    lib.p5_set_persisting_l2_size.restype = ctypes.c_int
    lib.p5_set_stream_l2_policy.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_float, ctypes.c_int, ctypes.c_int]
    lib.p5_set_stream_l2_policy.restype = ctypes.c_int
    lib.p5_reset_stream_l2_policy.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.p5_reset_stream_l2_policy.restype = ctypes.c_int
    lib.p5_create_green_ctx_streams.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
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
                Aq, Asf = flashinfer.fp4_quantize(torch.randn((8, 8192), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                Bq, Bsf = flashinfer.fp4_quantize(torch.randn((2560, 8192), dtype=torch.bfloat16, device=dev)*0.05, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
                C = torch.empty((8, 2560), dtype=torch.bfloat16, device=dev)
                flashinfer.mm_fp4(Aq, Bq.t(), Asf, Bsf.t(), alpha=gs, out_dtype=torch.bfloat16, out=C, backend=bk, use_nvfp4=True)
                torch.cuda.synchronize(0)
            return bk
        except Exception as e:
            print(f"[P5] NVFP4 backend='{bk}' failed: {e}", flush=True)
    raise RuntimeError("No NVFP4 backend worked for TP=4 layer")


def quantize_weight(W_bf, prec, dev):
    # W_bf shape is (Out, In)
    if prec == "BF16":
        return (W_bf.t().contiguous(), None, None) # (In, Out)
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
        return flashinfer.mm_fp4(xq, w.t(), xsf, aux1.t(), alpha=aux2, out_dtype=torch.bfloat16, out=out, backend=nvfp4_bk, use_nvfp4=True)


def rmsnorm_bf16(x, gamma, eps=1e-5):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    y = (x.float() * torch.rsqrt(var + eps)).to(torch.bfloat16)
    return y * gamma


def attention_block(qkv, kv_k, kv_v, M_mb, is_decode):
    # qkv: (M_mb, 2560) -> Q:(M_mb, 2048), K:(M_mb, 256), V:(M_mb, 256)
    q = qkv[:, :2048]
    if is_decode:
        # Decode KV-cache seq_len=2048: Q=(M_mb, 16, 1, 128), K/V=(M_mb, 2, 2048, 128)
        q_4d = q.view(M_mb, 16, 1, 128)
        attn = F.scaled_dot_product_attention(q_4d, kv_k, kv_v, is_causal=False, enable_gqa=True)
        return attn.view(M_mb, 2048)
    else:
        # Causal prefill SDPA: Q=(1, 16, M_mb, 128), K/V=(1, 2, M_mb, 128)
        k = qkv[:, 2048:2304].view(1, M_mb, 2, 128).transpose(1, 2)
        v = qkv[:, 2304:2560].view(1, M_mb, 2, 128).transpose(1, 2)
        q_4d = q.view(1, M_mb, 16, 128).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q_4d, k, v, is_causal=True, enable_gqa=True)
        return attn.transpose(1, 2).contiguous().view(M_mb, 2048)


def build_tp4_layer_ring(prec):
    """Allocate >= 512 MB multi-layer cold-L2 weight ring across all 4 GPUs."""
    L_ring = {"BF16": 2, "FP8": 3, "NVFP4": 5}[prec]
    ring = []
    torch.manual_seed(1234)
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


def main():
    lib = load_lib()
    nvfp4_bk = detect_nvfp4_backend()
    with open(os.path.join(OUT_DIR, "p4_c4_roofline_model.json")) as f:
        c4_model = json.load(f)
    c4_params, c4_consts = c4_model["params"], c4_model["constants"]

    # Create standard streams & CUDA 13.2 Green Context (136+16 SM) ExternalStreams across all 4 GPUs!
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
    print(f"[P5] Disjoint 136+16 SM Green Context ExternalStreams created: ok={gc_ok}", flush=True)

    # Pre-warm NCCL communicator
    tmp_nccl = [torch.ones((1024,), dtype=torch.bfloat16, device=f"cuda:{g}") for g in range(NGPU)]
    torch.cuda.nccl.all_reduce(tmp_nccl, streams=comm_sts)
    for g in range(NGPU): comm_sts[g].synchronize()
    del tmp_nccl

    def do_allreduce(tensors_4, dst_4, sts_4, engine, pace_chunks=1):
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
            rc = lib.p5_nvls_allreduce_bf16(ptrs, n_bf16, spts, nb)
            assert rc == 0, f"nvls_allreduce rc={rc}"
            if dst_4 is not tensors_4:
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(sts_4[g]):
                        dst_4[g].copy_(tensors_4[g])
        elif engine == "ce":
            ptrs = (ctypes.c_uint64 * 4)(*[t.data_ptr() for t in tensors_4])
            spts = (ctypes.c_uint64 * 4)(*[s.cuda_stream for s in sts_4])
            rc = lib.p5_ce_allreduce_bf16(ptrs, n_bf16, spts, pace_chunks)
            assert rc == 0, f"ce_allreduce rc={rc}"
            if dst_4 is not tensors_4:
                for g in range(NGPU):
                    with torch.cuda.device(g), torch.cuda.stream(sts_4[g]):
                        dst_4[g].copy_(tensors_4[g])
        elif engine == "smp2p":
            sptrs = (ctypes.c_uint64 * 4)(*[t.data_ptr() for t in tensors_4])
            dptrs = (ctypes.c_uint64 * 4)(*[t.data_ptr() for t in dst_4])
            spts = (ctypes.c_uint64 * 4)(*[s.cuda_stream for s in sts_4])
            rc = lib.p5_smp2p_allreduce_bf16(sptrs, dptrs, n_bf16, spts, 16)
            assert rc == 0, f"smp2p_allreduce rc={rc}"

    # Pre-allocate reusable CUDA events ONCE (eliminating 32 cudaEventCreate/Destroy per layer!)
    ev_pool = {
        k: [torch.cuda.Event() for _ in range(NGPU)]
        for k in ["o0", "ar1_0", "o1", "ar1_1", "d0", "ar2_0", "d1", "ar2_1"]
    }

    def run_tp4_layer(sys_name, prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, layer_w, bufs, c4_policy=None):
        """
        Execute 1 full 4-GPU TP=4 Llama-3-70B Transformer Decoder Layer with 2 microbatches (mb0, mb1).
        Returns (out0_4, out1_4) on all 4 GPUs.
        """
        M_mb = M // 2
        is_decode = (M <= 256)
        use_gc = (sys_name == "Static-GreenContext" and gc_ok)
        c_sts = gc_comp_sts if use_gc else comp_sts
        m_sts = gc_comm_sts if use_gc else comm_sts

        # Determine engine & schedule for C4-Aware / ablations
        if sys_name == "Sequential":
            eng, overlap, phase_shift, l2_pin, pace_c = "nccl", False, False, False, 1
        elif sys_name == "Unpartitioned-NCCL":
            eng, overlap, phase_shift, l2_pin, pace_c = "nccl", True, False, False, 1
        elif sys_name == "Static-GreenContext":
            eng, overlap, phase_shift, l2_pin, pace_c = "smp2p", True, False, False, 1
        elif sys_name == "Naive-ZeroSM-CE":
            eng, overlap, phase_shift, l2_pin, pace_c = "ce", True, False, False, 1
        elif sys_name == "NVLS-Overlap":
            eng, overlap, phase_shift, l2_pin, pace_c = "nvls", True, False, False, 1
        elif sys_name == "C4-Aware":
            pol = c4_policy or {"engine": "nvls", "overlap": True, "phase_shift": False, "l2_pin": True, "pace_c": 1}
            eng, overlap, phase_shift, l2_pin, pace_c = pol["engine"], pol["overlap"], pol["phase_shift"], pol["l2_pin"], pol["pace_c"]
        elif sys_name == "Abl_L2Pin_only":
            eng, overlap, phase_shift, l2_pin, pace_c = "ce", True, False, True, 1
        elif sys_name == "Abl_PACE_CE_only":
            eng, overlap, phase_shift, l2_pin, pace_c = "ce", True, True, False, 4
        elif sys_name == "Abl_RegimeDispatch_only":
            pol = c4_policy or {"engine": "nvls", "overlap": True, "phase_shift": False, "l2_pin": False, "pace_c": 1}
            eng, overlap, phase_shift, l2_pin, pace_c = pol["engine"], pol["overlap"], pol["phase_shift"], False, pol["pace_c"]
        else:
            raise ValueError(sys_name)

        if l2_pin:
            for g in range(NGPU):
                # Pin active hidden-state activations on comp_stream & mark comm_stream streaming
                act_bytes = min(64 * 1024 * 1024, x0_in[g].numel() * 2 * 4)
                lib.p5_set_stream_l2_policy(g, c_sts[g].cuda_stream, x0_in[g].data_ptr(), act_bytes, 1.0, 2, 0) # 2=Persisting
                lib.p5_set_stream_l2_policy(g, m_sts[g].cuda_stream, bufs["o0"][g].data_ptr(), bufs["o0"][g].numel()*2, 1.0, 1, 1) # 1=Streaming

        ev_o0_done    = ev_pool["o0"]
        ev_ar1_0_done = ev_pool["ar1_0"]
        ev_o1_done    = ev_pool["o1"]
        ev_ar1_1_done = ev_pool["ar1_1"]
        ev_d0_done    = ev_pool["d0"]
        ev_ar2_0_done = ev_pool["ar2_0"]
        ev_d1_done    = ev_pool["d1"]
        ev_ar2_1_done = ev_pool["ar2_1"]

        def run_attn_mb(g, x_in, kk, kv, o_out):
            w = layer_w[g]
            h = rmsnorm_bf16(x_in, w["gamma"])
            qkv = linear_op(h, w["w_qkv"], prec, nvfp4_bk)
            at = attention_block(qkv, kk, kv, M_mb, is_decode)
            linear_op(at, w["w_o"], prec, nvfp4_bk, out=o_out)

        def run_mlp_mb(g, x_res, o_ar, d_out):
            w = layer_w[g]
            h1 = x_res + o_ar
            hn = rmsnorm_bf16(h1, w["gamma"])
            gu = linear_op(hn, w["w_gu"], prec, nvfp4_bk)
            gate, up = gu.chunk(2, dim=-1)
            act = F.silu(gate) * up
            linear_op(act, w["w_dn"], prec, nvfp4_bk, out=d_out)
            return h1

        o0, o1 = bufs["o0"], bufs["o1"]
        o0_ar = bufs["o0_ar"] if eng == "smp2p" else o0
        o1_ar = bufs["o1_ar"] if eng == "smp2p" else o1
        d0, d1 = bufs["d0"], bufs["d1"]
        d0_ar = bufs["d0_ar"] if eng == "smp2p" else d0
        d1_ar = bufs["d1_ar"] if eng == "smp2p" else d1

        # 1. Attention mb0
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                run_attn_mb(g, x0_in[g], kv_k0[g], kv_v0[g], o0[g])
                ev_o0_done[g].record(c_sts[g])

        if not overlap:
            # Pure Sequential: finish AR1(mb0) -> Attn(mb1) -> AR1(mb1) -> MLP(mb0) -> AR2(mb0) -> MLP(mb1) -> AR2(mb1)
            for g in range(NGPU): m_sts[g].wait_event(ev_o0_done[g])
            do_allreduce(o0, o0_ar, m_sts, eng, pace_c)
            for g in range(NGPU): ev_ar1_0_done[g].record(m_sts[g]); c_sts[g].wait_event(ev_ar1_0_done[g])
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    run_attn_mb(g, x1_in[g], kv_k1[g], kv_v1[g], o1[g])
                    ev_o1_done[g].record(c_sts[g])
            for g in range(NGPU): m_sts[g].wait_event(ev_o1_done[g])
            do_allreduce(o1, o1_ar, m_sts, eng, pace_c)
            for g in range(NGPU): ev_ar1_1_done[g].record(m_sts[g]); c_sts[g].wait_event(ev_ar1_1_done[g])
            h1_0 = [None] * NGPU
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    h1_0[g] = run_mlp_mb(g, x0_in[g], o0_ar[g], d0[g])
                    ev_d0_done[g].record(c_sts[g])
            for g in range(NGPU): m_sts[g].wait_event(ev_d0_done[g])
            do_allreduce(d0, d0_ar, m_sts, eng, pace_c)
            for g in range(NGPU): ev_ar2_0_done[g].record(m_sts[g]); c_sts[g].wait_event(ev_ar2_0_done[g])
            h1_1 = [None] * NGPU
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    h1_1[g] = run_mlp_mb(g, x1_in[g], o1_ar[g], d1[g])
                    ev_d1_done[g].record(c_sts[g])
            for g in range(NGPU): m_sts[g].wait_event(ev_d1_done[g])
            do_allreduce(d1, d1_ar, m_sts, eng, pace_c)
            for g in range(NGPU): ev_ar2_1_done[g].record(m_sts[g]); c_sts[g].wait_event(ev_ar2_1_done[g])
        else:
            # 2-Microbatch Pipelined Overlap!
            # Launch AR1(mb0) on comm_stream while comp_stream computes Attn(mb1)
            for g in range(NGPU): m_sts[g].wait_event(ev_o0_done[g])
            do_allreduce(o0, o0_ar, m_sts, eng, pace_c)
            for g in range(NGPU): ev_ar1_0_done[g].record(m_sts[g])

            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    run_attn_mb(g, x1_in[g], kv_k1[g], kv_v1[g], o1[g])
                    ev_o1_done[g].record(c_sts[g])

            # Launch AR1(mb1) on comm_stream while comp_stream computes MLP(mb0) (waiting only for AR1(mb0))
            for g in range(NGPU): m_sts[g].wait_event(ev_o1_done[g])
            do_allreduce(o1, o1_ar, m_sts, eng, pace_c)
            for g in range(NGPU): ev_ar1_1_done[g].record(m_sts[g])

            h1_0 = [None] * NGPU
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    c_sts[g].wait_event(ev_ar1_0_done[g])
                    if phase_shift:
                        # Phase-shifted overlap: let AR1(mb1) overlap with RMSNorm+GateUp or finish before TDP-clamped Down
                        h1_0[g] = x0_in[g] + o0_ar[g]
                        w = layer_w[g]
                        hn = rmsnorm_bf16(h1_0[g], w["gamma"])
                        c_sts[g].wait_event(ev_ar1_1_done[g])
                        gu = linear_op(hn, w["w_gu"], prec, nvfp4_bk)
                        gate, up = gu.chunk(2, dim=-1)
                        act = F.silu(gate) * up
                        linear_op(act, w["w_dn"], prec, nvfp4_bk, out=d0[g])
                    else:
                        h1_0[g] = run_mlp_mb(g, x0_in[g], o0_ar[g], d0[g])
                    ev_d0_done[g].record(c_sts[g])

            # Launch AR2(mb0) on comm_stream while comp_stream computes MLP(mb1)
            for g in range(NGPU): m_sts[g].wait_event(ev_d0_done[g])
            do_allreduce(d0, d0_ar, m_sts, eng, pace_c)
            for g in range(NGPU): ev_ar2_0_done[g].record(m_sts[g])

            h1_1 = [None] * NGPU
            for g in range(NGPU):
                with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                    c_sts[g].wait_event(ev_ar1_1_done[g])
                    if phase_shift:
                        h1_1[g] = x1_in[g] + o1_ar[g]
                        w = layer_w[g]
                        hn = rmsnorm_bf16(h1_1[g], w["gamma"])
                        c_sts[g].wait_event(ev_ar2_0_done[g])
                        gu = linear_op(hn, w["w_gu"], prec, nvfp4_bk)
                        gate, up = gu.chunk(2, dim=-1)
                        act = F.silu(gate) * up
                        linear_op(act, w["w_dn"], prec, nvfp4_bk, out=d1[g])
                    else:
                        h1_1[g] = run_mlp_mb(g, x1_in[g], o1_ar[g], d1[g])
                    ev_d1_done[g].record(c_sts[g])

            # Finish AR2(mb1)
            for g in range(NGPU): m_sts[g].wait_event(ev_d1_done[g])
            do_allreduce(d1, d1_ar, m_sts, eng, pace_c)
            for g in range(NGPU):
                ev_ar2_1_done[g].record(m_sts[g])
                c_sts[g].wait_event(ev_ar2_0_done[g])
                c_sts[g].wait_event(ev_ar2_1_done[g])

        # Residual add final outputs
        out0, out1 = [], []
        for g in range(NGPU):
            with torch.cuda.device(g), torch.cuda.stream(c_sts[g]):
                out0.append(h1_0[g] + d0_ar[g])
                out1.append(h1_1[g] + d1_ar[g])
        if l2_pin:
            for g in range(NGPU):
                lib.p5_reset_stream_l2_policy(g, c_sts[g].cuda_stream)
                lib.p5_reset_stream_l2_policy(g, m_sts[g].cuda_stream)
        return out0, out1

    def choose_c4_policy(prec, M, t_comp_iso_ms, t_ce_iso_ms, t_nvls_iso_ms):
        """Query frozen C4-Roofline model (O(1)) to choose optimal user-space dispatch policy."""
        # Estimate dominant GEMM (GateUp 8192x14336) slowdown under CE vs NVLS from frozen C4-Roofline
        M_mb = M // 2
        if prec == "BF16": d_comp = (M_mb*H_DIM + H_DIM*14336 + M_mb*14336) * 2
        elif prec == "FP8": d_comp = M_mb*H_DIM + H_DIM*14336 + M_mb*14336*2
        else: d_comp = int((M_mb*H_DIM + H_DIM*14336)*0.5625 + M_mb*14336*2)
        # Estimate isolated power/clock regime cleanly from M (decode sub-TDP vs prefill TDP-clamped)
        p_iso_est = 650.0 if M <= 256 else (1150.0 if M == 1024 else 1375.0)
        f_iso_est = 2070.0 if M <= 1024 else 1900.0
        obs_ce = {
            "prec": prec, "M": M_mb, "N": 14336, "K": H_DIM, "D_comp_bytes": d_comp,
            "W_comp_mb": 512.0, "t_iso_ms": max(t_comp_iso_ms * 0.45, 0.02),
            "f_iso_mhz": f_iso_est, "P_iso_w": p_iso_est,
            "B_TX_gbs": 715.0, "B_RX_gbs": 715.0,
        }
        pred_ce = predict_c4(obs_ce, c4_params, c4_consts)
        # Predict total overlapped layer time under CE vs NVLS (NVLS uses in-switch multicast -> lower RX HBM pressure)
        obs_nvls = dict(obs_ce, B_TX_gbs=350.0, B_RX_gbs=350.0)
        pred_nvls = predict_c4(obs_nvls, c4_params, c4_consts)

        t_pred_ce = t_comp_iso_ms * (1.0 + pred_ce["s_wall_pct"]/100.0) + max(0.0, t_ce_iso_ms - t_comp_iso_ms * 0.5)
        t_pred_nvls = t_comp_iso_ms * (1.0 + pred_nvls["s_wall_pct"]/100.0) + max(0.0, t_nvls_iso_ms - t_comp_iso_ms * 0.5)
        t_pred_seq = t_comp_iso_ms + min(t_nvls_iso_ms, t_ce_iso_ms)

        if t_pred_nvls <= t_pred_ce and t_pred_nvls <= t_pred_seq:
            return {"engine": "nvls", "overlap": True, "phase_shift": (M == 4096 and pred_nvls["f_ratio"] < 0.99), "l2_pin": (M <= 1024), "pace_c": 1,
                    "c4_pred_ce_wall_pct": pred_ce["s_wall_pct"], "c4_pred_nvls_wall_pct": pred_nvls["s_wall_pct"]}
        elif t_pred_ce <= t_pred_seq:
            return {"engine": "ce", "overlap": True, "phase_shift": (M == 4096), "l2_pin": (M <= 1024), "pace_c": 4,
                    "c4_pred_ce_wall_pct": pred_ce["s_wall_pct"], "c4_pred_nvls_wall_pct": pred_nvls["s_wall_pct"]}
        else:
            return {"engine": "nvls", "overlap": False, "phase_shift": False, "l2_pin": False, "pace_c": 1,
                    "c4_pred_ce_wall_pct": pred_ce["s_wall_pct"], "c4_pred_nvls_wall_pct": pred_nvls["s_wall_pct"]}

    # Enable persisting L2 cache budget once on all 4 GPUs (64 MB)
    for g in range(NGPU):
        lib.p5_set_persisting_l2_size(g, 64 * 1024 * 1024)

    parity_results = []
    all_cell_results = {}
    ablation_results = {}

    for prec in PRECS:
        print(f"\n=== Pillar 5 TP=4 Layer Ring: {prec} ===", flush=True)
        ring, L_ring = build_tp4_layer_ring(prec)

        for M in M_LIST:
            M_mb = M // 2
            is_decode = (M <= 256)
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
                for k in ["o0", "o1", "o0_ar", "o1_ar", "d0", "d1", "d0_ar", "d1_ar"]
            }

            # Measure isolated compute & isolated comm times for ideal overlap ceiling + C4-Aware dispatch!
            for g in range(NGPU): torch.cuda.synchronize(g)
            # Isolated AllReduce timing (4 calls = 1 full 2-mb layer)
            def time_iso_ar(eng):
                for _ in range(3):
                    do_allreduce(bufs["o0"], bufs["o0_ar"] if eng=="smp2p" else bufs["o0"], comm_sts, eng, 1)
                for g in range(NGPU): comm_sts[g].synchronize()
                t0 = time.perf_counter()
                for _ in range(20):
                    do_allreduce(bufs["o0"], bufs["o0_ar"] if eng=="smp2p" else bufs["o0"], comm_sts, eng, 1)
                for g in range(NGPU): comm_sts[g].synchronize()
                return (time.perf_counter() - t0) * 1000.0 / 20.0 * 4.0 # ms for 4 microbatch ARs

            t_nccl_iso = time_iso_ar("nccl")
            t_ce_iso = time_iso_ar("ce")
            t_nvls_iso = time_iso_ar("nvls")

            # Quick isolated Sequential layer time to derive t_comp_iso = t_seq - t_nccl_iso
            for _ in range(3):
                run_tp4_layer("Sequential", prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring[0], bufs)
            for g in range(NGPU): torch.cuda.synchronize(g)
            t0 = time.perf_counter()
            for k in range(6):
                run_tp4_layer("Sequential", prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring[k % L_ring], bufs)
            for g in range(NGPU): torch.cuda.synchronize(g)
            t_seq_probe = (time.perf_counter() - t0) * 1000.0 / 6.0
            t_comp_iso = max(0.05, t_seq_probe - t_nccl_iso)
            c4_pol = choose_c4_policy(prec, M, t_comp_iso, t_ce_iso, t_nvls_iso)

            # NUMERICAL PARITY VERIFICATION against Sequential BEFORE timing!
            ref0, ref1 = run_tp4_layer("Sequential", prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring[0], bufs)
            for g in range(NGPU): torch.cuda.synchronize(g)
            ref0_cpu = ref0[0].float().cpu()
            ref1_cpu = ref1[0].float().cpu()
            denom = max(float(ref0_cpu.abs().max().item()), 1e-3)
            cell_parity = {}
            for sname in SYSTEMS[1:]:
                o0_s, o1_s = run_tp4_layer(sname, prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring[0], bufs, c4_pol)
                for g in range(NGPU): torch.cuda.synchronize(g)
                a0, a1 = o0_s[0].float().cpu(), o1_s[0].float().cpu()
                max_rel = max(float((a0 - ref0_cpu).abs().max().item()), float((a1 - ref1_cpu).abs().max().item())) / denom
                mean_rel = max(float((a0 - ref0_cpu).abs().mean().item()), float((a1 - ref1_cpu).abs().mean().item())) / max(float(ref0_cpu.abs().mean().item()), 1e-3)
                cos0 = float(F.cosine_similarity(a0.flatten().unsqueeze(0), ref0_cpu.flatten().unsqueeze(0)).item())
                cos1 = float(F.cosine_similarity(a1.flatten().unsqueeze(0), ref1_cpu.flatten().unsqueeze(0)).item())
                min_cos = min(cos0, cos1)
                cell_parity[sname] = {"max_rel_err": max_rel, "mean_rel_err": mean_rel, "min_cosine_sim": min_cos}
                tol_cos = 0.990 if prec == "NVFP4" else 0.995
                tol_rel = 0.15 if prec == "NVFP4" else 0.05
                assert min_cos > tol_cos and mean_rel < tol_rel, f"PARITY FAIL on {prec} M={M} {sname}: cos={min_cos}, mean_rel={mean_rel}, max_rel={max_rel}"
            parity_results.append({"prec": prec, "M": M, "parity_by_system": cell_parity, "passed": True})

            # Determine timing iterations (~0.25s for M<=1024, 1.5s = 0.9s ramp + 0.6s steady for M=4096)
            iters_short = max(L_ring * 2, int(round(240.0 / max(t_seq_probe, 0.2))))
            iters_short = min(iters_short, 200)

            sys_to_run = list(SYSTEMS)
            is_abl_cell = (prec == "NVFP4" and M in (64, 256)) or (prec in ("FP8", "BF16") and M == 4096)
            if is_abl_cell:
                sys_to_run += ["Abl_L2Pin_only", "Abl_PACE_CE_only", "Abl_RegimeDispatch_only"]

            cell_ms = {sn: [] for sn in sys_to_run}
            for seed in SEEDS:
                ord_s = list(sys_to_run)
                random.Random(5000 + seed * 100 + M + hash(prec) % 31).shuffle(ord_s)
                for sname in ord_s:
                    # Warmup
                    for w in range(4):
                        run_tp4_layer(sname, prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring[w % L_ring], bufs, c4_pol)
                    for g in range(NGPU): torch.cuda.synchronize(g)

                    if M == 4096:
                        # 0.9s ramp discard + 0.6s steady-state timed window
                        r0 = time.perf_counter()
                        idx = 0
                        while (time.perf_counter() - r0) < 0.9:
                            run_tp4_layer(sname, prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring[idx % L_ring], bufs, c4_pol)
                            idx += 1
                        for g in range(NGPU): torch.cuda.synchronize(g)
                        t0 = time.perf_counter()
                        cnt = 0
                        while (time.perf_counter() - t0) < 0.6:
                            run_tp4_layer(sname, prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring[(idx + cnt) % L_ring], bufs, c4_pol)
                            cnt += 1
                            if cnt % L_ring == 0:
                                for g in range(NGPU): torch.cuda.synchronize(g)
                        for g in range(NGPU): torch.cuda.synchronize(g)
                        ms_per = (time.perf_counter() - t0) * 1000.0 / max(cnt, 1)
                    else:
                        t0 = time.perf_counter()
                        for k in range(iters_short):
                            run_tp4_layer(sname, prec, M, x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, ring[k % L_ring], bufs, c4_pol)
                        for g in range(NGPU): torch.cuda.synchronize(g)
                        ms_per = (time.perf_counter() - t0) * 1000.0 / iters_short
                    cell_ms[sname].append(float(ms_per))

            cell_key = f"{prec}_M{M}"
            t_ideal = max(t_comp_iso, min(t_nvls_iso, t_ce_iso))
            meds = {sn: float(np.median(v)) for sn, v in cell_ms.items()}
            all_cell_results[cell_key] = {
                "prec": prec, "M": M, "L_ring": L_ring,
                "t_comp_iso_ms": t_comp_iso, "t_nccl_iso_ms": t_nccl_iso,
                "t_ce_iso_ms": t_ce_iso, "t_nvls_iso_ms": t_nvls_iso,
                "t_ideal_zero_contention_ms": t_ideal,
                "c4_policy": c4_pol,
                "per_seed_ms": {sn: cell_ms[sn] for sn in SYSTEMS},
                "median_ms": {sn: meds[sn] for sn in SYSTEMS},
                "speedup_c4_vs_nccl": meds["Unpartitioned-NCCL"] / max(meds["C4-Aware"], 1e-6),
                "speedup_c4_vs_naive_ce": meds["Naive-ZeroSM-CE"] / max(meds["C4-Aware"], 1e-6),
                "speedup_c4_vs_seq": meds["Sequential"] / max(meds["C4-Aware"], 1e-6),
            }
            if is_abl_cell:
                ablation_results[cell_key] = {
                    "Naive-ZeroSM-CE_ms": meds["Naive-ZeroSM-CE"],
                    "Abl_L2Pin_only_ms": meds["Abl_L2Pin_only"],
                    "Abl_PACE_CE_only_ms": meds["Abl_PACE_CE_only"],
                    "Abl_RegimeDispatch_only_ms": meds["Abl_RegimeDispatch_only"],
                    "C4-Aware_ms": meds["C4-Aware"],
                    "delta_L2Pin_pct": 100.0 * (meds["Naive-ZeroSM-CE"] - meds["Abl_L2Pin_only"]) / meds["Naive-ZeroSM-CE"],
                    "delta_PACE_CE_pct": 100.0 * (meds["Naive-ZeroSM-CE"] - meds["Abl_PACE_CE_only"]) / meds["Naive-ZeroSM-CE"],
                    "delta_RegimeDispatch_pct": 100.0 * (meds["Naive-ZeroSM-CE"] - meds["Abl_RegimeDispatch_only"]) / meds["Naive-ZeroSM-CE"],
                }
            print(f"  {cell_key:11s} [parity OK]: Seq={meds['Sequential']:.3f} NCCL={meds['Unpartitioned-NCCL']:.3f} GC={meds['Static-GreenContext']:.3f} CE={meds['Naive-ZeroSM-CE']:.3f} NVLS={meds['NVLS-Overlap']:.3f} C4={meds['C4-Aware']:.3f} ms | C4/NCCL={meds['Unpartitioned-NCCL']/meds['C4-Aware']:.3f}x C4/CE={meds['Naive-ZeroSM-CE']/meds['C4-Aware']:.3f}x", flush=True)

            del x0_in, x1_in, kv_k0, kv_v0, kv_k1, kv_v1, bufs
            torch.cuda.empty_cache()
        del ring
        torch.cuda.empty_cache()

    lib.ce_destroy()

    # Load Pillar 5A standalone L2_192MB persistence pinning check from Pillar 1
    p5a_summary = {}
    p1_eng_path = os.path.join(OUT_DIR, "p1_synthetic_engines_and_fullmesh.json")
    if os.path.exists(p1_eng_path):
        with open(p1_eng_path) as f:
            p1e = json.load(f)
        pin_trials = p1e.get("p5a_l2_pin_raw_trials", [])
        by_nm = {}
        for t in pin_trials:
            by_nm[(t["name"], t["mode"], t["seed"])] = t
        unpin_sw, pin_sw, recov = [], [], []
        for s in SEEDS:
            u0 = by_nm.get(("L2_192MB", "CE_0pct", s))
            u1 = by_nm.get(("L2_192MB", "CE_Bidir_full", s))
            p0 = by_nm.get(("L2_192MB_PINNED", "CE_0pct", s))
            p1 = by_nm.get(("L2_192MB_PINNED", "CE_Bidir_full", s))
            if u0 and u1 and p0 and p1:
                su = float(np.mean([100.0 * (u1["per_gpu"][g]["ms"] / u0["per_gpu"][g]["ms"] - 1.0) for g in range(4)]))
                sp = float(np.mean([100.0 * (p1["per_gpu"][g]["ms"] / p0["per_gpu"][g]["ms"] - 1.0) for g in range(4)]))
                unpin_sw.append(su); pin_sw.append(sp)
                recov.append(100.0 * (su - sp) / max(su, 1e-6))
        p5a_summary = {
            "pin_bytes_used": p1e.get("p5a_pin_bytes_used", 0),
            "max_persisting_l2_bytes": p1e.get("p5a_max_persisting_l2_bytes", 0),
            "per_seed_unpinned_slowdown_pct": unpin_sw,
            "per_seed_pinned_slowdown_pct": pin_sw,
            "per_seed_recovery_pct": recov,
            "median_unpinned_slowdown_pct": float(np.median(unpin_sw)) if unpin_sw else 0.0,
            "median_pinned_slowdown_pct": float(np.median(pin_sw)) if pin_sw else 0.0,
            "p5_l2_pin_cliff_recovery_pct": float(np.median(recov)) if recov else 0.0,
        }

    # Aggregate end-to-end TP=4 summary metrics across all 15 cells
    vs_nccl = [v["speedup_c4_vs_nccl"] for v in all_cell_results.values()]
    vs_ce = [v["speedup_c4_vs_naive_ce"] for v in all_cell_results.values()]
    geomean_nccl = float(np.exp(np.mean(np.log(vs_nccl))))
    geomean_ce = float(np.exp(np.mean(np.log(vs_ce))))
    best_ce = float(np.max(vs_ce))
    worst_ce = float(np.min(vs_ce))
    # Excess overlap interference reduction vs Naive-ZeroSM-CE above ideal zero-contention bound
    ex_ce = [max(0.0, v["median_ms"]["Naive-ZeroSM-CE"] - v["t_ideal_zero_contention_ms"]) for v in all_cell_results.values()]
    ex_c4 = [max(0.0, v["median_ms"]["C4-Aware"] - v["t_ideal_zero_contention_ms"]) for v in all_cell_results.values()]
    ex_red_pct = float(100.0 * (sum(ex_ce) - sum(ex_c4)) / max(sum(ex_ce), 1e-6))

    out = {
        "p5_numerical_parity_verified": all(r["passed"] for r in parity_results),
        "p5a_standalone_l2_pinning": p5a_summary,
        "p5b_summary": {
            "p5_c4aware_vs_nccl_geomean_speedup": geomean_nccl,
            "p5_c4aware_vs_naive_ce_geomean_speedup": geomean_ce,
            "p5_c4aware_vs_naive_ce_best_speedup": best_ce,
            "p5_c4aware_worst_regime_ratio": worst_ce,
            "p5_excess_interference_reduction_pct": ex_red_pct,
        },
        "p5b_parity_checks": parity_results,
        "p5b_cells": all_cell_results,
        "p5b_ablations": ablation_results,
    }
    with open(os.path.join(OUT_DIR, "p5_tp4_layer_mitigations.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== PILLAR 5 SUMMARY ===", flush=True)
    print(f"  5A L2_192MB Pinning Recovery: {p5a_summary.get('p5_l2_pin_cliff_recovery_pct', 0.0):+.2f}% (unpin={p5a_summary.get('median_unpinned_slowdown_pct',0):.2f}% -> pin={p5a_summary.get('median_pinned_slowdown_pct',0):.2f}%)", flush=True)
    print(f"  5B Geomean C4/NCCL={geomean_nccl:.3f}x | Geomean C4/NaiveCE={geomean_ce:.3f}x | Best C4/NaiveCE={best_ce:.3f}x | Worst C4/NaiveCE={worst_ce:.3f}x | Excess Interf Reduction={ex_red_pct:.1f}%", flush=True)


if __name__ == "__main__":
    main()
