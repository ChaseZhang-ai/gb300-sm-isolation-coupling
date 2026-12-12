#include <cuda.h>
#include <cuda_runtime.h>
#include "nvml_sampler.hpp"

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <random>
#include <fstream>
#include <iomanip>
#include <thread>
#include <atomic>
#include <chrono>

using namespace cute;

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(err), (int)err); \
        exit(1); \
    } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult err = (call); \
    if (err != CUDA_SUCCESS) { \
        const char* s = nullptr; cuGetErrorString(err, &s); \
        fprintf(stderr, "CU error %s:%d: %s (%d)\n", __FILE__, __LINE__, s ? s : "unknown", (int)err); \
        exit(1); \
    } \
} while(0)

// =========================================================================
// Genuine Blackwell sm_100a tcgen05 1-CTA vs 2-CTA BF16 GEMM (CUTLASS 4.x)
// =========================================================================
using ElementA = cutlass::bfloat16_t;
using ElementB = cutlass::bfloat16_t;
using ElementC = cutlass::bfloat16_t;
using ElementAcc = float;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
static constexpr int AlignA = 128 / cutlass::sizeof_bits<ElementA>::value;
static constexpr int AlignB = 128 / cutlass::sizeof_bits<ElementB>::value;
static constexpr int AlignC = 128 / cutlass::sizeof_bits<ElementC>::value;

// 1-CTA: tcgen05.mma.cta_group::1, Cluster <1,1,1>, Tile <128,128,64>
using Tile1Cta = Shape<_128, _128, _64>;
using Cluster1Cta = Shape<_1, _1, _1>;
using Epilogue1Cta = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    Tile1Cta, Cluster1Cta, cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAcc, ElementAcc,
    ElementC, LayoutC, AlignC,
    ElementC, LayoutC, AlignC,
    cutlass::epilogue::TmaWarpSpecialized1Sm
>::CollectiveOp;
using Mainloop1Cta = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, AlignA,
    ElementB, LayoutB, AlignB,
    ElementAcc,
    Tile1Cta, Cluster1Cta,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epilogue1Cta::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized1SmSm100
>::CollectiveOp;
using GemmKernel1Cta = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, Mainloop1Cta, Epilogue1Cta, void>;
using Gemm1Cta = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel1Cta>;

// 2-CTA: tcgen05.mma.cta_group::2, Cluster <2,1,1>, Tile <256,128,64>
using Tile2Cta = Shape<_256, _128, _64>;
using Cluster2Cta = Shape<_2, _1, _1>;
using Epilogue2Cta = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    Tile2Cta, Cluster2Cta, cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAcc, ElementAcc,
    ElementC, LayoutC, AlignC,
    ElementC, LayoutC, AlignC,
    cutlass::epilogue::TmaWarpSpecialized2Sm
>::CollectiveOp;
using Mainloop2Cta = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, AlignA,
    ElementB, LayoutB, AlignB,
    ElementAcc,
    Tile2Cta, Cluster2Cta,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epilogue2Cta::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100
>::CollectiveOp;
using GemmKernel2Cta = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, Mainloop2Cta, Epilogue2Cta, void>;
using Gemm2Cta = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel2Cta>;

template <typename GemmT>
int run_cutlass_gemm(int dev_id, int sm_cnt, int M, int N, int K,
                     ElementA* dA, ElementB* dB, ElementC* dC,
                     void* dWS, size_t ws_bytes, cudaStream_t stream, int iters)
{
    using StrideA = typename GemmT::GemmKernel::StrideA;
    using StrideB = typename GemmT::GemmKernel::StrideB;
    using StrideC = typename GemmT::GemmKernel::StrideC;
    using StrideD = typename GemmT::GemmKernel::StrideD;
    StrideA sA = cute::make_stride(int64_t(K), cute::Int<1>{}, int64_t(M) * K);
    StrideB sB = cute::make_stride(int64_t(K), cute::Int<1>{}, int64_t(N) * K);
    StrideC sC = cute::make_stride(int64_t(N), cute::Int<1>{}, int64_t(M) * N);
    StrideD sD = cute::make_stride(int64_t(N), cute::Int<1>{}, int64_t(M) * N);

    cutlass::KernelHardwareInfo hw{};
    hw.device_id = dev_id;
    hw.sm_count = sm_cnt;

    typename GemmT::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K, 1},
        {dA, sA, dB, sB},
        {{1.0f, 0.0f}, dC, sC, dC, sD},
        hw
    };
    GemmT gemm;
    cutlass::Status st = gemm.can_implement(args);
    if (st != cutlass::Status::kSuccess) return 1000 + (int)st;
    size_t req_ws = GemmT::get_workspace_size(args);
    if (req_ws > ws_bytes) return 2000;
    st = gemm.initialize(args, dWS, stream);
    if (st != cutlass::Status::kSuccess) return 3000 + (int)st;
    for (int i = 0; i < iters; ++i) {
        st = gemm.run(stream);
        if (st != cutlass::Status::kSuccess) return 4000 + (int)st;
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    return 0;
}

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}

__global__ void record_smids_kernel(uint32_t* __restrict__ smid_bitmap, int spin_cycles) {
    if (threadIdx.x == 0) {
        uint32_t sm = get_smid();
        atomicOr(&smid_bitmap[sm / 32], 1U << (sm % 32));
        uint64_t c0 = clock64();
        while ((clock64() - c0) < (uint64_t)spin_cycles) {}
    }
}

__global__ void uniform_sm_kernel(uint4* __restrict__ buf, size_t n_vec4, int work_iters, uint64_t* __restrict__ sink) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t idx = tid % n_vec4;
    uint4 v = buf[idx];
    float a = __uint_as_float(v.x | 0x3f800000U);
    float b = __uint_as_float(v.y | 0x3f800000U);
    float c = __uint_as_float(v.z | 0x3f800000U);
    float d = __uint_as_float(v.w | 0x3f800000U);
    for (int it = 0; it < work_iters; ++it) {
        if ((it & 63) == 0) {
            uint4 u = buf[(idx + (size_t)it * 257ULL) % n_vec4];
            a = fmaf(a, 0.99999f, __uint_as_float(u.x | 0x3f800000U) * 1e-4f);
        }
        #pragma unroll 8
        for (int k = 0; k < 16; ++k) {
            a = fmaf(a, 0.999991f, b);
            b = fmaf(b, 0.999989f, c);
            c = fmaf(c, 0.999987f, d);
            d = fmaf(d, 0.999983f, a);
        }
    }
    if (a == -123456.7f) sink[tid % 256] = (uint64_t)__float_as_uint(a + b + c + d);
}

__global__ void sm_p2p_comm_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec4, int passes) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = __ldcg(&src[i]);
            __stcs(&dst[i], v);
        }
    }
}

struct GcConfig {
    std::string name, subtest;
    int actual_s_comp = 0, actual_s_comm = 0;
    bool valid = false;
    int create_rc = 0;
    CUgreenCtx gctx_comp[4] = {}, gctx_comm[4] = {};
    CUstream stream_comp[4] = {}, stream_comm[4] = {};
    std::vector<int> smids_comp_gpu0, smids_comm_gpu0;
};

static std::vector<int> probe_stream_smids(CUstream st, int max_smem_sm) {
    uint32_t* d_bm = nullptr;
    CHECK_CUDA(cudaMalloc(&d_bm, 8 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_bm, 0, 8 * sizeof(uint32_t)));
    int dyn_smem = (max_smem_sm / 2) + 4096;
    if (dyn_smem > 160 * 1024) dyn_smem = 160 * 1024;
    CHECK_CUDA(cudaFuncSetAttribute(record_smids_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
    for (int w = 0; w < 3; ++w)
        record_smids_kernel<<<256, 32, dyn_smem, (cudaStream_t)st>>>(d_bm, 200000);
    CHECK_CU(cuStreamSynchronize(st));
    uint32_t h_bm[8] = {};
    CHECK_CUDA(cudaMemcpy(h_bm, d_bm, 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_bm));
    std::vector<int> out;
    for (int s = 0; s < 256; ++s) if (h_bm[s / 32] & (1U << (s % 32))) out.push_back(s);
    return out;
}

static bool make_gctx_from_res(CUdevice dev, const CUdevResource& res, CUgreenCtx* gctx, CUstream* st) {
    CUdevResourceDesc desc = nullptr;
    if (cuDevResourceGenerateDesc(&desc, (CUdevResource*)&res, 1) != CUDA_SUCCESS) return false;
    if (cuGreenCtxCreate(gctx, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) return false;
    return (cuGreenCtxStreamCreate(st, *gctx, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS);
}

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : "artifacts";
    CHECK_CU(cuInit(0));
    const int ngpu = 4;
    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        for (int p = 0; p < ngpu; ++p) if (p != g) {
            cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CHECK_CUDA(e);
            cudaGetLastError();
        }
    }
    CHECK_CUDA(cudaSetDevice(0));
    int sm_count = 152, max_smem_sm = 233472;
    CHECK_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
    CHECK_CUDA(cudaDeviceGetAttribute(&max_smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));

    // Known GB300 empirical die cluster from Probe 0 v1 (fallback if probe0_topology.json differs)
    std::vector<int> die_cluster(sm_count, 0);
    {
        std::ifstream pf(out_dir + "/probe0_topology.json");
        std::string txt((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
        size_t pos = txt.find("\"empirical_cluster_assignments\": [");
        if (pos != std::string::npos) {
            pos = txt.find('[', pos) + 1;
            size_t end = txt.find(']', pos);
            std::string arr = txt.substr(pos, end - pos);
            int idx = 0;
            for (char ch : arr) if ((ch == '0' || ch == '1') && idx < sm_count) die_cluster[idx++] = ch - '0';
        }
    }

    std::vector<GcConfig> configs;

    // Helper using single-call cuDevSmResourceSplit (coscheduledSmCount=2) OR SplitByCount
    auto add_multi_split = [&](const std::string& name, const std::string& subtest,
                               std::vector<unsigned int> grp_sizes, int comp_idx, int comm_idx,
                               bool use_split_by_count) {
        GcConfig cfg;
        cfg.name = name; cfg.subtest = subtest; cfg.valid = true;
        for (int g = 0; g < ngpu; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CUdevice dev; CHECK_CU(cuDeviceGet(&dev, g));
            CUdevResource smRes; memset(&smRes, 0, sizeof(smRes));
            CHECK_CU(cuDeviceGetDevResource(dev, &smRes, CU_DEV_RESOURCE_TYPE_SM));
            if (comm_idx < 0) {
                cfg.actual_s_comp = smRes.sm.smCount;
                cfg.actual_s_comm = 0;
                CHECK_CU(cuStreamCreate(&cfg.stream_comp[g], CU_STREAM_NON_BLOCKING));
                cfg.stream_comm[g] = nullptr;
            } else if (use_split_by_count) {
                CUdevResource r0{}, rem{};
                unsigned int nb = 1;
                CUresult r = cuDevSmResourceSplitByCount(&r0, &nb, &smRes, &rem, 0, grp_sizes[0]);
                if (r != CUDA_SUCCESS) { cfg.valid = false; cfg.create_rc = (int)r; break; }
                CUdevResource& rc_res = (comp_idx == 0) ? r0 : rem;
                CUdevResource& rm_res = (comm_idx == 0) ? r0 : rem;
                cfg.actual_s_comp = rc_res.sm.smCount;
                cfg.actual_s_comm = rm_res.sm.smCount;
                if (!make_gctx_from_res(dev, rc_res, &cfg.gctx_comp[g], &cfg.stream_comp[g]) ||
                    !make_gctx_from_res(dev, rm_res, &cfg.gctx_comm[g], &cfg.stream_comm[g])) {
                    cfg.valid = false; cfg.create_rc = -1; break;
                }
            } else {
                unsigned int nb = (unsigned int)grp_sizes.size();
                std::vector<CUdevResource> res(nb);
                std::vector<CU_DEV_SM_RESOURCE_GROUP_PARAMS> gp(nb);
                memset(res.data(), 0, nb * sizeof(CUdevResource));
                memset(gp.data(), 0, nb * sizeof(CU_DEV_SM_RESOURCE_GROUP_PARAMS));
                CUdevResource rem{};
                for (unsigned int k = 0; k < nb; ++k) {
                    gp[k].smCount = grp_sizes[k];
                    gp[k].coscheduledSmCount = 2;
                }
                CUresult r = cuDevSmResourceSplit(res.data(), nb, &smRes, &rem, 0, gp.data());
                if (r != CUDA_SUCCESS) { cfg.valid = false; cfg.create_rc = (int)r; break; }
                cfg.actual_s_comp = res[comp_idx].sm.smCount;
                cfg.actual_s_comm = res[comm_idx].sm.smCount;
                if (!make_gctx_from_res(dev, res[comp_idx], &cfg.gctx_comp[g], &cfg.stream_comp[g]) ||
                    !make_gctx_from_res(dev, res[comm_idx], &cfg.gctx_comm[g], &cfg.stream_comm[g])) {
                    cfg.valid = false; cfg.create_rc = -1; break;
                }
            }
        }
        if (cfg.valid) {
            CHECK_CUDA(cudaSetDevice(0));
            cfg.smids_comp_gpu0 = probe_stream_smids(cfg.stream_comp[0], max_smem_sm);
            if (cfg.stream_comm[0]) cfg.smids_comm_gpu0 = probe_stream_smids(cfg.stream_comm[0], max_smem_sm);
            int d0 = 0, d1 = 0;
            for (int sm : cfg.smids_comp_gpu0) if (sm < sm_count) { if (die_cluster[sm] == 0) d0++; else d1++; }
            printf("GC %-22s: valid=1 comp=%d (smids=%zu, d0=%d, d1=%d, min=%d, max=%d) comm=%d\n",
                   cfg.name.c_str(), cfg.actual_s_comp, cfg.smids_comp_gpu0.size(), d0, d1,
                   cfg.smids_comp_gpu0.empty() ? -1 : cfg.smids_comp_gpu0.front(),
                   cfg.smids_comp_gpu0.empty() ? -1 : cfg.smids_comp_gpu0.back(),
                   cfg.actual_s_comm);
        } else {
            printf("GC %-22s: FAILED rc=%d\n", cfg.name.c_str(), cfg.create_rc);
        }
        configs.push_back(cfg);
    };

    // Sub-test 3A
    add_multi_split("152+0",  "3A", {152}, 0, -1, false);
    add_multi_split("144+8",  "3A", {144, 8}, 0, 1, true);
    add_multi_split("136+16", "3A", {136, 16}, 0, 1, true);
    add_multi_split("128+24", "3A", {128, 24}, 0, 1, true);
    add_multi_split("120+32", "3A", {120, 32}, 0, 1, true);
    add_multi_split("80+72",  "3A", {80, 72}, 0, 1, true);
    add_multi_split("76+76",  "3A", {76, 76}, 0, 1, false);

    // Sub-test 3B: Equal-SM Physical Placements (S_comp = 72, S_comm = 16) via single-call cuDevSmResourceSplit!
    add_multi_split("Placement_Low",          "3B", {72, 16, 64}, 0, 1, false);
    add_multi_split("Placement_High",         "3B", {16, 64, 72}, 2, 0, false);
    add_multi_split("Placement_Mid_CrossDie", "3B", {16, 24, 72, 40}, 2, 0, false);

    // Save ch3_smid_assignments.json
    {
        std::ofstream f(out_dir + "/ch3_smid_assignments.json");
        f << "{\n  \"sm_count\": " << sm_count << ",\n  \"green_contexts\": [\n";
        for (size_t i = 0; i < configs.size(); ++i) {
            const auto& c = configs[i];
            int d0 = 0, d1 = 0, cd0 = 0, cd1 = 0;
            for (int sm : c.smids_comp_gpu0) if (sm < sm_count) { if (die_cluster[sm] == 0) d0++; else d1++; }
            for (int sm : c.smids_comm_gpu0) if (sm < sm_count) { if (die_cluster[sm] == 0) cd0++; else cd1++; }
            f << "    {\"name\": \"" << c.name << "\", \"subtest\": \"" << c.subtest
              << "\", \"valid\": " << (c.valid ? "true" : "false")
              << ", \"create_rc\": " << c.create_rc
              << ", \"s_comp\": " << c.actual_s_comp << ", \"s_comm\": " << c.actual_s_comm
              << ", \"comp_die0_count\": " << d0 << ", \"comp_die1_count\": " << d1
              << ", \"comm_die0_count\": " << cd0 << ", \"comm_die1_count\": " << cd1
              << ", \"comp_smids_gpu0\": [";
            for (size_t k = 0; k < c.smids_comp_gpu0.size(); ++k) f << c.smids_comp_gpu0[k] << (k + 1 < c.smids_comp_gpu0.size() ? "," : "");
            f << "], \"comm_smids_gpu0\": [";
            for (size_t k = 0; k < c.smids_comm_gpu0.size(); ++k) f << c.smids_comm_gpu0[k] << (k + 1 < c.smids_comm_gpu0.size() ? "," : "");
            f << "]}" << (i + 1 < configs.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }

    // Allocate GEMM & uniform buffers (wave-exact M=6144, N=6144, K=4096)
    const int M = 6144, N = 6144, K = 4096;
    const size_t bytesA = (size_t)M * K * sizeof(ElementA);
    const size_t bytesB = (size_t)K * N * sizeof(ElementB);
    const size_t bytesC = (size_t)M * N * sizeof(ElementC);
    const size_t ws_bytes = 64ULL * 1024 * 1024;
    const size_t unif_bytes = 32ULL * 1024 * 1024;
    const size_t p2p_bytes = 64ULL * 1024 * 1024;

    ElementA *dA[4]; ElementB *dB[4]; ElementC *dC[4];
    void *dWS[4], *dUnif[4], *dP2Psrc[4], *dP2Pdst[4];
    uint64_t *dSink[4];
    cudaEvent_t ev0[4], ev1[4];

    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMalloc(&dA[g], bytesA)); CHECK_CUDA(cudaMemset(dA[g], 0x3c, bytesA));
        CHECK_CUDA(cudaMalloc(&dB[g], bytesB)); CHECK_CUDA(cudaMemset(dB[g], 0x3c, bytesB));
        CHECK_CUDA(cudaMalloc(&dC[g], bytesC)); CHECK_CUDA(cudaMemset(dC[g], 0x00, bytesC));
        CHECK_CUDA(cudaMalloc(&dWS[g], ws_bytes));
        CHECK_CUDA(cudaMalloc(&dUnif[g], unif_bytes)); CHECK_CUDA(cudaMemset(dUnif[g], 0x3c, unif_bytes));
        CHECK_CUDA(cudaMalloc(&dSink[g], 256 * sizeof(uint64_t)));
        CHECK_CUDA(cudaMalloc(&dP2Psrc[g], p2p_bytes)); CHECK_CUDA(cudaMemset(dP2Psrc[g], 0x22 + g, p2p_bytes));
        CHECK_CUDA(cudaMalloc(&dP2Pdst[g], p2p_bytes)); CHECK_CUDA(cudaMemset(dP2Pdst[g], 0x00, p2p_bytes));
        CHECK_CUDA(cudaEventCreate(&ev0[g])); CHECK_CUDA(cudaEventCreate(&ev1[g]));
    }

    // Calibrate W_1cta (CUTLASS 1Sm), W_2cta (CUTLASS 2Sm), and W_uniform on GPU 0 (152 SMs)
    auto cal_cutlass = [&](bool is_2cta) -> int {
        CHECK_CUDA(cudaSetDevice(0));
        cudaStream_t st = (cudaStream_t)configs[0].stream_comp[0];
        int rc = is_2cta
            ? run_cutlass_gemm<Gemm2Cta>(0, sm_count, M, N, K, dA[0], dB[0], dC[0], dWS[0], ws_bytes, st, 5)
            : run_cutlass_gemm<Gemm1Cta>(0, sm_count, M, N, K, dA[0], dB[0], dC[0], dWS[0], ws_bytes, st, 5);
        CHECK_CUDA(cudaStreamSynchronize(st));
        if (rc != 0) { printf("Calibrate %s FAILED rc=%d\n", is_2cta ? "W_2cta" : "W_1cta", rc); return 50; }
        CHECK_CUDA(cudaEventRecord(ev0[0], st));
        rc = is_2cta
            ? run_cutlass_gemm<Gemm2Cta>(0, sm_count, M, N, K, dA[0], dB[0], dC[0], dWS[0], ws_bytes, st, 50)
            : run_cutlass_gemm<Gemm1Cta>(0, sm_count, M, N, K, dA[0], dB[0], dC[0], dWS[0], ws_bytes, st, 50);
        CHECK_CUDA(cudaEventRecord(ev1[0], st));
        CHECK_CUDA(cudaEventSynchronize(ev1[0]));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[0], ev1[0]));
        double sec_per = (ms * 1e-3) / 50.0;
        int it = std::max(50, (int)std::ceil(0.52 / sec_per));
        printf("  Calibrated CUTLASS %s: %.3f ms/iter (%.1f TFLOPS), iters=%d\n",
               is_2cta ? "W_2cta(2Sm <2,1,1>)" : "W_1cta(1Sm <1,1,1>)",
               sec_per * 1e3, (2.0 * M * N * K) / sec_per / 1e12, it);
        return it;
    };
    int iters_1cta = cal_cutlass(false);
    int iters_2cta = cal_cutlass(true);

    int unif_work_iters = 800000;
    {
        CHECK_CUDA(cudaSetDevice(0));
        cudaStream_t st = (cudaStream_t)configs[0].stream_comp[0];
        size_t nv4 = unif_bytes / sizeof(uint4);
        uniform_sm_kernel<<<8 * sm_count, 256, 0, st>>>((uint4*)dUnif[0], nv4, 1000, dSink[0]);
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaEventRecord(ev0[0], st));
        uniform_sm_kernel<<<8 * sm_count, 256, 0, st>>>((uint4*)dUnif[0], nv4, 50000, dSink[0]);
        CHECK_CUDA(cudaEventRecord(ev1[0], st));
        CHECK_CUDA(cudaEventSynchronize(ev1[0]));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[0], ev1[0]));
        unif_work_iters = std::max(50000, (int)std::ceil(50000.0 * (0.52 / (ms * 1e-3))));
        printf("  Calibrated W_uniform: 50000 iters = %.1f ms -> using work_iters=%d\n", ms, unif_work_iters);
    }

    NvmlSampler nvml(ngpu, 10);
    nvml.start();

    struct Ch3Cond { int cfg_idx; std::string workload; bool overlapped; };
    std::vector<Ch3Cond> conds;
    for (size_t i = 0; i < configs.size(); ++i) {
        if (!configs[i].valid) continue;
        for (const std::string& wl : {"W_uniform", "W_1cta", "W_2cta"}) {
            conds.push_back({(int)i, wl, false});
            if (configs[i].actual_s_comm > 0) conds.push_back({(int)i, wl, true});
        }
    }

    struct Ch3Record {
        int seed; std::string config_name, subtest, workload; bool overlapped;
        int s_comp, s_comm, launch_rc;
        double elapsed_s[4], throughput[4], comm_bw_gbs[4], sm_clock_mhz[4], power_w[4];
    };
    std::vector<Ch3Record> records;
    const size_t unif_nv4 = unif_bytes / sizeof(uint4);
    const size_t p2p_nv4 = p2p_bytes / sizeof(uint4);

    for (int seed : {0, 1, 2, 3, 4}) {
        std::vector<int> order(conds.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(3100 + seed);
        std::shuffle(order.begin(), order.end(), rng);
        printf("=== Channel 3 CUTLASS Seed %d (%zu conditions) ===\n", seed, conds.size());
        fflush(stdout);

        for (int idx : order) {
            const auto& c = conds[idx];
            const auto& cfg = configs[c.cfg_idx];

            std::atomic<bool> stop_comm{false}, in_win{false};
            std::atomic<uint64_t> comm_tx_bytes[4];
            for (int g = 0; g < ngpu; ++g) comm_tx_bytes[g].store(0);
            std::vector<std::thread> comm_threads;

            if (c.overlapped && cfg.actual_s_comm > 0) {
                for (int g = 0; g < ngpu; ++g) {
                    comm_threads.emplace_back([&, g]() {
                        CHECK_CUDA(cudaSetDevice(g));
                        int peer = g ^ 1;
                        int comm_grid = std::max(1, cfg.actual_s_comm);
                        cudaStream_t st = (cudaStream_t)cfg.stream_comm[g];
                        while (!stop_comm.load(std::memory_order_relaxed)) {
                            sm_p2p_comm_kernel<<<comm_grid, 512, 0, st>>>((const uint4*)dP2Psrc[g], (uint4*)dP2Pdst[peer], p2p_nv4, 4);
                            cudaStreamSynchronize(st);
                            if (in_win.load(std::memory_order_relaxed))
                                comm_tx_bytes[g].fetch_add(4ULL * p2p_bytes, std::memory_order_relaxed);
                        }
                    });
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }

            int run_iters = (c.workload == "W_uniform") ? unif_work_iters
                : std::max(20, (int)std::round((double)(c.workload == "W_1cta" ? iters_1cta : iters_2cta) * ((double)cfg.actual_s_comp / (double)sm_count)));

            // Warmup & launch validity check
            int launch_rc = 0;
            for (int g = 0; g < ngpu; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                cudaStream_t st = (cudaStream_t)cfg.stream_comp[g];
                if (c.workload == "W_uniform") {
                    uniform_sm_kernel<<<8 * cfg.actual_s_comp, 256, 0, st>>>((uint4*)dUnif[g], unif_nv4, 1000, dSink[g]);
                    cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess) launch_rc = (int)e;
                } else if (c.workload == "W_1cta") {
                    int rc = run_cutlass_gemm<Gemm1Cta>(g, cfg.actual_s_comp, M, N, K, dA[g], dB[g], dC[g], dWS[g], ws_bytes, st, 10);
                    if (rc != 0) launch_rc = rc;
                } else {
                    int rc = run_cutlass_gemm<Gemm2Cta>(g, cfg.actual_s_comp, M, N, K, dA[g], dB[g], dC[g], dWS[g], ws_bytes, st, 10);
                    if (rc != 0) launch_rc = rc;
                }
            }
            if (launch_rc == 0) {
                for (int g = 0; g < ngpu; ++g) {
                    CHECK_CUDA(cudaSetDevice(g));
                    cudaError_t e = cudaStreamSynchronize((cudaStream_t)cfg.stream_comp[g]);
                    if (e != cudaSuccess) launch_rc = (int)e;
                }
            } else {
                for (int g = 0; g < ngpu; ++g) { cudaSetDevice(g); cudaGetLastError(); }
            }

            Ch3Record rec{};
            rec.seed = seed; rec.config_name = cfg.name; rec.subtest = cfg.subtest;
            rec.workload = c.workload; rec.overlapped = c.overlapped;
            rec.s_comp = cfg.actual_s_comp; rec.s_comm = cfg.actual_s_comm;
            rec.launch_rc = launch_rc;

            if (launch_rc == 0) {
                double t_nvml_0 = nvml.now_ms();
                auto tw0 = std::chrono::steady_clock::now();
                in_win.store(true);
                for (int g = 0; g < ngpu; ++g) {
                    CHECK_CUDA(cudaSetDevice(g));
                    cudaStream_t st = (cudaStream_t)cfg.stream_comp[g];
                    CHECK_CUDA(cudaEventRecord(ev0[g], st));
                    if (c.workload == "W_uniform") {
                        uniform_sm_kernel<<<8 * cfg.actual_s_comp, 256, 0, st>>>((uint4*)dUnif[g], unif_nv4, run_iters, dSink[g]);
                    } else if (c.workload == "W_1cta") {
                        int rc = run_cutlass_gemm<Gemm1Cta>(g, cfg.actual_s_comp, M, N, K, dA[g], dB[g], dC[g], dWS[g], ws_bytes, st, run_iters);
                        if (rc != 0) rec.launch_rc = rc;
                    } else {
                        int rc = run_cutlass_gemm<Gemm2Cta>(g, cfg.actual_s_comp, M, N, K, dA[g], dB[g], dC[g], dWS[g], ws_bytes, st, run_iters);
                        if (rc != 0) rec.launch_rc = rc;
                    }
                    CHECK_CUDA(cudaEventRecord(ev1[g], st));
                }
                for (int g = 0; g < ngpu; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventSynchronize(ev1[g])); }
                double win_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
                in_win.store(false);
                double t_nvml_1 = nvml.now_ms();

                auto nstats = nvml.summarize_window(t_nvml_0, t_nvml_1);
                for (int g = 0; g < ngpu; ++g) {
                    float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[g], ev1[g]));
                    rec.elapsed_s[g] = ms * 1e-3;
                    if (c.workload == "W_uniform") {
                        rec.throughput[g] = (double)(8 * cfg.actual_s_comp) * (double)run_iters / rec.elapsed_s[g] / 1e6;
                    } else {
                        rec.throughput[g] = (2.0 * (double)M * N * K * (double)run_iters) / rec.elapsed_s[g] / 1e12;
                    }
                    int peer = g ^ 1;
                    rec.comm_bw_gbs[g] = c.overlapped
                        ? ((double)(comm_tx_bytes[g].load() + comm_tx_bytes[peer].load()) / win_s / 1e9)
                        : 0.0;
                    rec.sm_clock_mhz[g] = nstats[g].mean_sm_clock_mhz;
                    rec.power_w[g] = nstats[g].mean_power_w;
                }
            }

            if (c.overlapped && cfg.actual_s_comm > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                stop_comm.store(true);
                for (auto& th : comm_threads) if (th.joinable()) th.join();
            }
            records.push_back(rec);
            nvml.clear();
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
        }
    }

    // Write ch3_green_context.json
    {
        std::ofstream f(out_dir + "/ch3_green_context.json");
        f << std::fixed << std::setprecision(4);
        f << "{\n";
        f << "  \"gemm_shape\": {\"M\": " << M << ", \"N\": " << N << ", \"K\": " << K << ", \"tile_128x128_count\": " << ((M / 128) * (N / 128)) << "},\n";
        f << "  \"kernel_1cta\": \"CUTLASS_4.4.2_KernelTmaWarpSpecialized1SmSm100_Tile128x128x64_Cluster1x1x1\",\n";
        f << "  \"kernel_2cta\": \"CUTLASS_4.4.2_KernelTmaWarpSpecialized2SmSm100_Tile256x128x64_Cluster2x1x1\",\n";
        f << "  \"trials\": [\n";
        for (size_t i = 0; i < records.size(); ++i) {
            const auto& r = records[i];
            f << "    {\"seed\": " << r.seed << ", \"config\": \"" << r.config_name << "\", \"subtest\": \"" << r.subtest
              << "\", \"workload\": \"" << r.workload << "\", \"overlapped\": " << (r.overlapped ? "true" : "false")
              << ", \"s_comp\": " << r.s_comp << ", \"s_comm\": " << r.s_comm << ", \"launch_rc\": " << r.launch_rc
              << ", \"elapsed_s\": [" << r.elapsed_s[0] << "," << r.elapsed_s[1] << "," << r.elapsed_s[2] << "," << r.elapsed_s[3] << "]"
              << ", \"throughput\": [" << r.throughput[0] << "," << r.throughput[1] << "," << r.throughput[2] << "," << r.throughput[3] << "]"
              << ", \"comm_bw_gbs\": [" << r.comm_bw_gbs[0] << "," << r.comm_bw_gbs[1] << "," << r.comm_bw_gbs[2] << "," << r.comm_bw_gbs[3] << "]"
              << ", \"sm_clock_mhz\": [" << r.sm_clock_mhz[0] << "," << r.sm_clock_mhz[1] << "," << r.sm_clock_mhz[2] << "," << r.sm_clock_mhz[3] << "]"
              << ", \"power_w\": [" << r.power_w[0] << "," << r.power_w[1] << "," << r.power_w[2] << "," << r.power_w[3] << "]}"
              << (i + 1 < records.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }

    nvml.stop();
    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        cudaFree(dA[g]); cudaFree(dB[g]); cudaFree(dC[g]); cudaFree(dWS[g]);
        cudaFree(dUnif[g]); cudaFree(dSink[g]); cudaFree(dP2Psrc[g]); cudaFree(dP2Pdst[g]);
        cudaEventDestroy(ev0[g]); cudaEventDestroy(ev1[g]);
    }
    printf("Channel 3 CUTLASS 1-CTA/2-CTA & 3B Placement completed successfully (%zu trials).\n", records.size());
    return 0;
}
