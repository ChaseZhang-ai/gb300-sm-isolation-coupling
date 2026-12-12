#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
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
#include <map>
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
// Genuine Blackwell tcgen05 1Sm (<1,1,1>) vs 2Sm (<2,1,1>) BF16 GEMM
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

using Tile1Cta = Shape<_128, _128, _64>;
using Cluster1Cta = Shape<_1, _1, _1>;
using Epilogue1Cta = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    Tile1Cta, Cluster1Cta, cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAcc, ElementAcc, ElementC, LayoutC, AlignC, ElementC, LayoutC, AlignC,
    cutlass::epilogue::TmaWarpSpecialized1Sm
>::CollectiveOp;
using Mainloop1Cta = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, AlignA, ElementB, LayoutB, AlignB, ElementAcc,
    Tile1Cta, Cluster1Cta,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epilogue1Cta::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized1SmSm100
>::CollectiveOp;
using Gemm1Cta = cutlass::gemm::device::GemmUniversalAdapter<
    cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, Mainloop1Cta, Epilogue1Cta, void>>;

using Tile2Cta = Shape<_256, _128, _64>;
using Cluster2Cta = Shape<_2, _1, _1>;
using Epilogue2Cta = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    Tile2Cta, Cluster2Cta, cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAcc, ElementAcc, ElementC, LayoutC, AlignC, ElementC, LayoutC, AlignC,
    cutlass::epilogue::TmaWarpSpecialized2Sm
>::CollectiveOp;
using Mainloop2Cta = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, AlignA, ElementB, LayoutB, AlignB, ElementAcc,
    Tile2Cta, Cluster2Cta,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epilogue2Cta::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100
>::CollectiveOp;
using Gemm2Cta = cutlass::gemm::device::GemmUniversalAdapter<
    cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, Mainloop2Cta, Epilogue2Cta, void>>;

// Run rotated-ring GEMMs (cycles over R weight matrices >= 512 MB so every iter is Cold-L2!)
template <typename GemmT>
int run_cutlass_ring(int dev_id, int sm_cnt, int M, int N, int K,
                     ElementA* dA, const std::vector<ElementB*>& dBs, ElementC* dC,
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
    const int R = (int)dBs.size();
    std::vector<GemmT> gemms(R);
    for (int r = 0; r < R; ++r) {
        typename GemmT::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {M, N, K, 1},
            {dA, sA, dBs[r], sB},
            {{1.0f, 0.0f}, dC, sC, dC, sD},
            hw
        };
        if (gemms[r].can_implement(args) != cutlass::Status::kSuccess) return 1000;
        if (GemmT::get_workspace_size(args) > ws_bytes) return 2000;
        if (gemms[r].initialize(args, dWS, stream) != cutlass::Status::kSuccess) return 3000;
    }
    for (int i = 0; i < iters; ++i) {
        if (gemms[i % R].run(stream) != cutlass::Status::kSuccess) return 4000;
    }
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : (int)e;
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

// L2-shared working-set kernel (used for die-skew vs die-balanced NV-HBI traffic test!)
__global__ void l2_shared_work_kernel(uint4* __restrict__ buf, size_t n_vec4, int passes, uint64_t* __restrict__ sink) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = buf[i];
            v.x += 1U;
            acc ^= v.x;
            buf[i] = v;
        }
    }
    if (acc == 0xdeadbeefU) sink[tid & 255] = acc;
}

// SMID-gated 64-SM kernel: only blocks landing on allowed SMIDs execute the L2-shared workload!
__global__ void smid_gated_l2_kernel(
    uint4* __restrict__ buf, size_t n_vec4, int passes,
    const uint32_t* __restrict__ allowed_bitmap, uint32_t* __restrict__ active_sm_cnt, uint64_t* __restrict__ sink)
{
    uint32_t sm = get_smid();
    bool ok = (allowed_bitmap[sm / 32] & (1U << (sm % 32))) != 0;
    if (!ok) return;
    __shared__ int rank;
    if (threadIdx.x == 0) rank = (int)atomicAdd(active_sm_cnt, 1U);
    __syncthreads();
    if (rank >= 64) return;
    size_t tid = (size_t)rank * blockDim.x + threadIdx.x;
    size_t stride = 64ULL * blockDim.x;
    uint32_t acc = 0;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = buf[i];
            v.x += 1U;
            acc ^= v.x;
            buf[i] = v;
        }
    }
    if (acc == 0xdeadbeefU) sink[tid & 255] = acc;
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

struct NvlsBar { uint32_t* enter[4]; uint32_t* exit[4]; };
__global__ void p3_nvls_ar(uint4* __restrict__ mc_ptr, size_t n_vec4, int gpu_id, uint32_t step_val, NvlsBar bars) {
    const int b = blockIdx.x;
    if (threadIdx.x == 0) {
        __threadfence_system();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* rf = &bars.enter[p][b * 4 + gpu_id];
            asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(rf), "r"(step_val) : "memory");
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* lf = &bars.enter[gpu_id][b * 4 + p];
            uint32_t v = 0;
            do { asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(lf) : "memory"); } while (v < step_val);
        }
    }
    __syncthreads();
    size_t chunk = (n_vec4 + 3ULL) / 4ULL;
    size_t start = (size_t)gpu_id * chunk;
    size_t end = start + chunk; if (end > n_vec4) end = n_vec4;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = start + tid; idx < end; idx += stride) {
        uint64_t addr = (uint64_t)(mc_ptr + idx);
        uint32_t r0, r1, r2, r3;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(addr) : "memory");
        asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* rf = &bars.exit[p][b * 4 + gpu_id];
            asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(rf), "r"(step_val) : "memory");
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* lf = &bars.exit[gpu_id][b * 4 + p];
            uint32_t v = 0;
            do { asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(lf) : "memory"); } while (v < step_val);
        }
    }
}

static std::vector<int> probe_stream_smids(CUstream st, int max_smem_sm) {
    uint32_t* d_bm = nullptr;
    CHECK_CUDA(cudaMalloc(&d_bm, 8 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_bm, 0, 8 * sizeof(uint32_t)));
    int dyn_smem = std::min(160 * 1024, (max_smem_sm / 2) + 4096);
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

static bool make_gctx(CUdevice dev, const CUdevResource& res, CUgreenCtx* gc, CUstream* st) {
    CUdevResourceDesc desc = nullptr;
    if (cuDevResourceGenerateDesc(&desc, (CUdevResource*)&res, 1) != CUDA_SUCCESS) return false;
    if (cuGreenCtxCreate(gc, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) return false;
    return cuGreenCtxStreamCreate(st, *gc, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS;
}

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : "artifacts";
    CHECK_CU(cuInit(0));
    constexpr int NGPU = 4;
    const std::vector<int> SEEDS = {0, 1, 2, 3, 4};

    for (int g = 0; g < NGPU; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        for (int p = 0; p < NGPU; ++p) if (p != g) {
            cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CHECK_CUDA(e);
            cudaGetLastError();
        }
    }
    CHECK_CUDA(cudaSetDevice(0));
    int sm_count = 152, max_smem_sm = 233472;
    CHECK_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
    CHECK_CUDA(cudaDeviceGetAttribute(&max_smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));

    // Read Probe 0 empirical 76+76 die map
    std::vector<int> die_map(sm_count, 0);
    {
        std::ifstream pf(out_dir + "/p0_preflight_probe.json");
        std::string txt((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
        size_t pos = txt.find("\"empirical_cluster_assignments\": [");
        if (pos != std::string::npos) {
            pos = txt.find('[', pos) + 1;
            size_t end = txt.find(']', pos);
            std::string arr = txt.substr(pos, end - pos);
            int idx = 0;
            for (char ch : arr) if ((ch == '0' || ch == '1') && idx < sm_count) die_map[idx++] = ch - '0';
        }
    }
    int d0_tot = 0, d1_tot = 0;
    for (int c : die_map) { if (c == 0) d0_tot++; else d1_tot++; }
    printf("Pillar 3 loaded Probe 0 die map: d0=%d, d1=%d\n", d0_tot, d1_tot);

    NvmlSampler nvml(NGPU, 10);
    nvml.start();

    // Allocate cold-L2 CUTLASS buffers (>= 512 MB weight rings) for K in {1024, 8192, 16384}
    const int M = 6144, N = 6144;
    const int MAX_K = 16384;
    const size_t WS_BYTES = 64ULL * 1024 * 1024;
    ElementA* dA[NGPU] = {};
    ElementC* dC[NGPU] = {};
    void* dWS[NGPU] = {};
    // 604 MB weight pool per GPU (re-sliced into R=42 for K=1024, R=6 for K=8192, R=3 for K=16384!)
    const size_t B_POOL_ELEMS = 3ULL * (size_t)N * (size_t)MAX_K; // 3 * 6144 * 16384 = 604 MB!
    ElementB* dB_pool[NGPU] = {};
    uint4* d_l2_buf[NGPU] = {};
    uint64_t* d_sink[NGPU] = {};
    void* d_p2p_src[NGPU] = {};
    void* d_p2p_dst[NGPU] = {};
    cudaStream_t ce_st[NGPU] = {};
    const size_t P2P_CHUNK = 64ULL * 1024 * 1024;
    const size_t L2_TEST_BYTES = 64ULL * 1024 * 1024; // 64 MB L2-resident shared working set

    for (int g = 0; g < NGPU; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMalloc(&dA[g], (size_t)M * MAX_K * sizeof(ElementA)));
        CHECK_CUDA(cudaMalloc(&dC[g], (size_t)M * N * sizeof(ElementC)));
        CHECK_CUDA(cudaMalloc(&dWS[g], WS_BYTES));
        CHECK_CUDA(cudaMalloc(&dB_pool[g], B_POOL_ELEMS * sizeof(ElementB)));
        CHECK_CUDA(cudaMemset(dA[g], 0x3c, (size_t)M * MAX_K * sizeof(ElementA)));
        CHECK_CUDA(cudaMemset(dB_pool[g], 0x3c, B_POOL_ELEMS * sizeof(ElementB)));
        CHECK_CUDA(cudaMemset(dC[g], 0, (size_t)M * N * sizeof(ElementC)));
        CHECK_CUDA(cudaMalloc(&d_l2_buf[g], L2_TEST_BYTES));
        CHECK_CUDA(cudaMemset(d_l2_buf[g], 0x22 + g, L2_TEST_BYTES));
        CHECK_CUDA(cudaMalloc(&d_sink[g], 1024));
        CHECK_CUDA(cudaMalloc(&d_p2p_src[g], P2P_CHUNK));
        CHECK_CUDA(cudaMalloc(&d_p2p_dst[g], P2P_CHUNK));
        CHECK_CUDA(cudaMemset(d_p2p_src[g], 0x41 + g, P2P_CHUNK));
        CHECK_CUDA(cudaMemset(d_p2p_dst[g], 0x00, P2P_CHUNK));
        CHECK_CUDA(cudaStreamCreateWithFlags(&ce_st[g], cudaStreamNonBlocking));
    }

    auto get_B_ring = [&](int g, int K) {
        int R = (K == 1024) ? 42 : ((K == 8192) ? 6 : 3);
        size_t stride_elems = (size_t)N * (size_t)K;
        std::vector<ElementB*> ring(R);
        for (int r = 0; r < R; ++r) ring[r] = dB_pool[g] + (size_t)r * stride_elems;
        return ring;
    };

    // Build Green Contexts for Pillar 3A (cosched=8 for all S_comp + cosched=2 at S_comp={72,80})
    struct GcEntry {
        std::string label;
        int s_comp, s_comm, cosched_align;
        CUgreenCtx gc_comp[4] = {}, gc_comm[4] = {};
        CUstream st_comp[4] = {}, st_comm[4] = {};
        std::vector<int> smids_comp, smids_comm;
        int d0_comp = 0, d1_comp = 0;
        bool valid = true;
    };
    std::map<std::string, GcEntry> gcs;

    auto create_gc = [&](const std::string& label, int s_comp, bool ignore_cosched) {
        GcEntry e;
        e.label = label; e.s_comp = s_comp; e.s_comm = sm_count - s_comp;
        e.cosched_align = ignore_cosched ? 2 : 8;
        unsigned int flags = ignore_cosched ? CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING : 0;
        for (int g = 0; g < NGPU; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CUdevice dev; CHECK_CU(cuDeviceGet(&dev, g));
            if (s_comp == sm_count) {
                CHECK_CU(cuStreamCreate(&e.st_comp[g], CU_STREAM_NON_BLOCKING));
            } else {
                CUdevResource smRes{}, r_comp{}, r_comm{};
                CHECK_CU(cuDeviceGetDevResource(dev, &smRes, CU_DEV_RESOURCE_TYPE_SM));
                unsigned int nb = 1;
                CUresult cr = cuDevSmResourceSplitByCount(&r_comp, &nb, &smRes, &r_comm, flags, (unsigned int)s_comp);
                if (cr != CUDA_SUCCESS) { e.valid = false; break; }
                e.s_comp = r_comp.sm.smCount;
                e.s_comm = r_comm.sm.smCount;
                e.cosched_align = r_comp.sm.smCoscheduledAlignment;
                if (!make_gctx(dev, r_comp, &e.gc_comp[g], &e.st_comp[g]) ||
                    !make_gctx(dev, r_comm, &e.gc_comm[g], &e.st_comm[g])) {
                    e.valid = false; break;
                }
            }
        }
        if (e.valid) {
            CHECK_CUDA(cudaSetDevice(0));
            e.smids_comp = probe_stream_smids(e.st_comp[0], max_smem_sm);
            if (e.st_comm[0]) e.smids_comm = probe_stream_smids(e.st_comm[0], max_smem_sm);
            for (int sm : e.smids_comp) { if (sm < sm_count && die_map[sm] == 0) e.d0_comp++; else e.d1_comp++; }
            printf("  GC %-20s: valid=1 s_comp=%3d (align=%d, smids=%zu, d0=%d, d1=%d) s_comm=%3d\n",
                   label.c_str(), e.s_comp, e.cosched_align, e.smids_comp.size(), e.d0_comp, e.d1_comp, e.s_comm);
        } else {
            printf("  GC %-20s: FAILED\n", label.c_str());
        }
        gcs[label] = e;
    };

    printf("=== Creating Pillar 3A Green Contexts ===\n");
    for (int s : {152, 144, 136, 128, 120, 80, 72}) create_gc("S" + std::to_string(s) + "_cosched8", s, false);
    for (int s : {80, 72}) create_gc("S" + std::to_string(s) + "_cosched2", s, true);

    // Calibrate cold-L2 CUTLASS 1Sm & 2Sm iterations per K for ~0.25s timed window
    std::map<std::pair<int,int>, int> cutlass_iters; // (K, is2sm) -> iters
    printf("=== Calibrating Cold-L2 CUTLASS 1Sm & 2Sm across K={1024,8192,16384} ===\n");
    for (int K : {1024, 8192, 16384}) {
        auto ring0 = get_B_ring(0, K);
        CHECK_CUDA(cudaSetDevice(0));
        cudaEvent_t a0, a1; CHECK_CUDA(cudaEventCreate(&a0)); CHECK_CUDA(cudaEventCreate(&a1));
        cudaStream_t s0 = (cudaStream_t)gcs["S152_cosched8"].st_comp[0];
        for (int is2 : {0, 1}) {
            // Warmup
            int rc = is2 ? run_cutlass_ring<Gemm2Cta>(0, 152, M, N, K, dA[0], ring0, dC[0], dWS[0], WS_BYTES, s0, 6)
                         : run_cutlass_ring<Gemm1Cta>(0, 152, M, N, K, dA[0], ring0, dC[0], dWS[0], WS_BYTES, s0, 6);
            if (rc != 0) { fprintf(stderr, "CUTLASS warmup rc=%d K=%d is2=%d\n", rc, K, is2); exit(1); }
            CHECK_CUDA(cudaStreamSynchronize(s0));
            int probe_it = (K == 1024) ? 84 : ((K == 8192) ? 18 : 12);
            CHECK_CUDA(cudaEventRecord(a0, s0));
            if (is2) run_cutlass_ring<Gemm2Cta>(0, 152, M, N, K, dA[0], ring0, dC[0], dWS[0], WS_BYTES, s0, probe_it);
            else     run_cutlass_ring<Gemm1Cta>(0, 152, M, N, K, dA[0], ring0, dC[0], dWS[0], WS_BYTES, s0, probe_it);
            CHECK_CUDA(cudaEventRecord(a1, s0));
            CHECK_CUDA(cudaEventSynchronize(a1));
            float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, a0, a1));
            double ms_per = ms / (double)probe_it;
            double tflops = (2.0 * M * N * (double)K) / (ms_per * 1e-3) / 1e12;
            int R = (int)ring0.size();
            int it = std::max(R, (int)llround(220.0 / std::max(ms_per, 0.02)));
            it = ((it + R - 1) / R) * R;
            cutlass_iters[{K, is2}] = it;
            printf("  K=%5d %s (R=%2d, %.0fMB): %.3f ms/iter (%.1f TFLOPS) -> iters=%d (~%.0f ms)\n",
                   K, is2 ? "2Sm" : "1Sm", R, R * (double)N * K * 2.0 / 1e6, ms_per, tflops, it, it * ms_per);
        }
        CHECK_CUDA(cudaEventDestroy(a0)); CHECK_CUDA(cudaEventDestroy(a1));
    }

    // Helper to time a 4-GPU CUTLASS run on a given GC (isolated or with background comm)
    struct P3Trial {
        std::string subtest, gc_label, kernel, comm_mode;
        int K = 0, s_comp = 0, s_comm = 0, cosched_align = 8, seed = 0;
        double ms_4[4] = {}, tflops_4[4] = {}, comm_bidir_4[4] = {}, sm_clk_4[4] = {}, power_4[4] = {};
    };
    std::vector<P3Trial> p3a_trials, p3c_trials;

    auto run_cutlass_4gpu = [&](const std::string& subtest, const GcEntry& gc, int K, bool is2, int seed) -> P3Trial {
        P3Trial tr;
        tr.subtest = subtest; tr.gc_label = gc.label; tr.kernel = is2 ? "2Sm" : "1Sm"; tr.comm_mode = "isolated";
        tr.K = K; tr.s_comp = gc.s_comp; tr.s_comm = gc.s_comm; tr.cosched_align = gc.cosched_align; tr.seed = seed;
        int iters = cutlass_iters[{K, is2 ? 1 : 0}];
        cudaEvent_t e0[4], e1[4];
        for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventCreate(&e0[g])); CHECK_CUDA(cudaEventCreate(&e1[g])); }
        double t0 = nvml.now_ms();
        for (int g = 0; g < NGPU; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            auto ring = get_B_ring(g, K);
            cudaStream_t s = (cudaStream_t)gc.st_comp[g];
            CHECK_CUDA(cudaEventRecord(e0[g], s));
            int rc = is2 ? run_cutlass_ring<Gemm2Cta>(g, gc.s_comp, M, N, K, dA[g], ring, dC[g], dWS[g], WS_BYTES, s, iters)
                         : run_cutlass_ring<Gemm1Cta>(g, gc.s_comp, M, N, K, dA[g], ring, dC[g], dWS[g], WS_BYTES, s, iters);
            if (rc != 0) { fprintf(stderr, "CUTLASS err rc=%d gc=%s K=%d is2=%d\n", rc, gc.label.c_str(), K, (int)is2); exit(1); }
            CHECK_CUDA(cudaEventRecord(e1[g], s));
        }
        for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventSynchronize(e1[g])); }
        double t1 = nvml.now_ms();
        auto nst = nvml.summarize_window(t0, t1);
        for (int g = 0; g < NGPU; ++g) {
            float ms = 0; CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventElapsedTime(&ms, e0[g], e1[g]));
            tr.ms_4[g] = ms;
            tr.tflops_4[g] = (2.0 * M * N * (double)K * iters) / (ms * 1e-3) / 1e12;
            tr.sm_clk_4[g] = nst[g].mean_sm_clock_mhz;
            tr.power_4[g] = nst[g].mean_power_w;
            CHECK_CUDA(cudaEventDestroy(e0[g])); CHECK_CUDA(cudaEventDestroy(e1[g]));
        }
        nvml.clear();
        return tr;
    };

    // =========================================================================
    // PILLAR 3A: Cold-L2 K-Sweep + Isolated cosched=8 vs cosched=2
    // =========================================================================
    struct P3ACond { std::string subtest; std::string gc; int K; bool is2; };
    std::vector<P3ACond> p3a_conds;
    for (int K : {1024, 8192}) {
        for (int s : {152, 144, 136, 128, 120, 80, 72}) {
            p3a_conds.push_back({"3A_coldL2_Ksweep", "S" + std::to_string(s) + "_cosched8", K, false});
            p3a_conds.push_back({"3A_coldL2_Ksweep", "S" + std::to_string(s) + "_cosched8", K, true});
        }
    }
    for (int s : {152, 128, 120, 72}) {
        p3a_conds.push_back({"3A_coldL2_Ksweep", "S" + std::to_string(s) + "_cosched8", 16384, false});
        p3a_conds.push_back({"3A_coldL2_Ksweep", "S" + std::to_string(s) + "_cosched8", 16384, true});
    }
    for (int s : {80, 72}) {
        p3a_conds.push_back({"3A_cosched_iso", "S" + std::to_string(s) + "_cosched2", 8192, false});
        p3a_conds.push_back({"3A_cosched_iso", "S" + std::to_string(s) + "_cosched2", 8192, true});
    }
    printf("=== Running Pillar 3A (%zu conditions x 5 seeds) ===\n", p3a_conds.size());
    for (int seed : SEEDS) {
        printf("  Pillar 3A Seed %d...\n", seed); fflush(stdout);
        std::mt19937 rng(3000 + seed);
        auto ord = p3a_conds;
        std::shuffle(ord.begin(), ord.end(), rng);
        for (const auto& c : ord) p3a_trials.push_back(run_cutlass_4gpu(c.subtest, gcs[c.gc], c.K, c.is2, seed));
    }

    // =========================================================================
    // PILLAR 3B: Explicitly Die-Skewed vs Die-Balanced Green Contexts
    // =========================================================================
    printf("=== Running Pillar 3B: 19x8-SM Slice Die Mapping & Die-Skew vs Die-Balanced ===\n");
    struct SliceInfo { int idx; std::vector<int> smids; int d0 = 0, d1 = 0; CUdevResource res{}; CUgreenCtx gc[4] = {}; CUstream st[4] = {}; };
    std::vector<SliceInfo> slices(19);
    int n_slices = 0;
    int multi_merge_rc = -999;
    {
        for (int g = 0; g < NGPU; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CUdevice dev; CHECK_CU(cuDeviceGet(&dev, g));
            CUdevResource smRes{}, outRes[19]{}, rem{};
            CHECK_CU(cuDeviceGetDevResource(dev, &smRes, CU_DEV_RESOURCE_TYPE_SM));
            unsigned int nb = 19;
            CHECK_CU(cuDevSmResourceSplitByCount(outRes, &nb, &smRes, &rem, 0, 8));
            if (g == 0) n_slices = (int)nb;
            for (unsigned int k = 0; k < nb && k < 19; ++k) {
                slices[k].idx = (int)k;
                if (g == 0) slices[k].res = outRes[k];
                make_gctx(dev, outRes[k], &slices[k].gc[g], &slices[k].st[g]);
            }
        }
        CHECK_CUDA(cudaSetDevice(0));
        printf("  cuDevSmResourceSplitByCount(minCount=8, flags=0) returned n_slices=%d valid 8-SM slices\n", n_slices);
        for (int k = 0; k < n_slices; ++k) {
            slices[k].smids = probe_stream_smids(slices[k].st[0], max_smem_sm);
            for (int sm : slices[k].smids) { if (sm < sm_count && die_map[sm] == 0) slices[k].d0++; else slices[k].d1++; }
            printf("  Slice %2d: sm_cnt=%zu, d0=%d, d1=%d (min=%d, max=%d)\n",
                   k, slices[k].smids.size(), slices[k].d0, slices[k].d1,
                   slices[k].smids.empty() ? -1 : slices[k].smids.front(),
                   slices[k].smids.empty() ? -1 : slices[k].smids.back());
        }
    }
    // Sort ONLY valid 8-SM slice indices by Die-0 count descending
    std::vector<int> d0_slices, d1_slices;
    for (int k = 0; k < n_slices; ++k) {
        if (slices[k].d0 >= slices[k].d1) d0_slices.push_back(k);
        else d1_slices.push_back(k);
    }
    std::sort(d0_slices.begin(), d0_slices.end(), [&](int a, int b){ return slices[a].d0 > slices[b].d0; });
    std::sort(d1_slices.begin(), d1_slices.end(), [&](int a, int b){ return slices[a].d1 > slices[b].d1; });
    // Test cuDevResourceGenerateDesc multi-SM merge (6 Die-0-dominant slices)
    {
        CHECK_CUDA(cudaSetDevice(0));
        CUdevResource arr[6];
        for (int i = 0; i < 6; ++i) arr[i] = slices[d0_slices[i % d0_slices.size()]].res;
        CUdevResourceDesc desc = nullptr;
        CUresult mr = cuDevResourceGenerateDesc(&desc, arr, 6);
        multi_merge_rc = (int)mr;
        printf("  cuDevResourceGenerateDesc(6 SM resources) rc=%d\n", multi_merge_rc);
    }

    // Run BOTH:
    // (i) Concurrent Multi-Slice 48-SM Green Contexts (6 Die-0-dominant 8-SM GCs vs 3 Die-0 + 3 Die-1 8-SM GCs)
    // (ii) Single-Slice 8-SM Die-0 vs 8-SM Die-1
    // (iii) SMID-gated 64-SM Pure-Die-0 (100% Die 0) vs 32+32 Die-Balanced (50/50) on 64 MB shared L2 workload (isolated & CE-100%)
    struct DieSkewRec {
        std::string test, variant, comm_mode;
        int seed = 0, d0_sms = 0, d1_sms = 0;
        double ms_4[4] = {}, bw_gbs_4[4] = {};
    };
    std::vector<DieSkewRec> p3b_recs;

    // Select 6 Die-0-dominant and 3+3 Die-balanced slice sets
    std::vector<int> skew6, bal6;
    for (int i = 0; i < 6 && i < (int)d0_slices.size(); ++i) skew6.push_back(d0_slices[i]);
    for (int i = 0; i < 3 && i < (int)d0_slices.size(); ++i) bal6.push_back(d0_slices[i]);
    for (int i = 0; i < 3 && i < (int)d1_slices.size(); ++i) bal6.push_back(d1_slices[i]);
    int skew6_d0 = 0, skew6_d1 = 0, bal6_d0 = 0, bal6_d1 = 0;
    for (int k : skew6) { skew6_d0 += slices[k].d0; skew6_d1 += slices[k].d1; }
    for (int k : bal6)  { bal6_d0  += slices[k].d0; bal6_d1  += slices[k].d1; }
    printf("  Multi-Slice 48-SM: DieSkew_6x8=(d0=%d, d1=%d), DieBal_3+3x8=(d0=%d, d1=%d)\n", skew6_d0, skew6_d1, bal6_d0, bal6_d1);

    // Prepare SMID bitmaps for 64-SM Pure Die-0 (64/0) vs 64-SM Die-Balanced (32/32)
    uint32_t h_bm_d0[8] = {}, h_bm_bal[8] = {};
    int c_d0 = 0, c_b0 = 0, c_b1 = 0;
    for (int s = 0; s < sm_count; ++s) {
        if (die_map[s] == 0 && c_d0 < 64) { h_bm_d0[s / 32] |= (1U << (s % 32)); c_d0++; }
        if (die_map[s] == 0 && c_b0 < 32) { h_bm_bal[s / 32] |= (1U << (s % 32)); c_b0++; }
        if (die_map[s] == 1 && c_b1 < 32) { h_bm_bal[s / 32] |= (1U << (s % 32)); c_b1++; }
    }
    uint32_t *d_bm_d0[NGPU] = {}, *d_bm_bal[NGPU] = {}, *d_act_cnt[NGPU] = {};
    for (int g = 0; g < NGPU; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMalloc(&d_bm_d0[g], 32));  CHECK_CUDA(cudaMemcpy(d_bm_d0[g], h_bm_d0, 32, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_bm_bal[g], 32)); CHECK_CUDA(cudaMemcpy(d_bm_bal[g], h_bm_bal, 32, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_act_cnt[g], 4));
    }

    // Background CE helper for 3B & 3C
    std::atomic<bool> bg_stop{false}, bg_in_win{false};
    std::atomic<uint64_t> bg_bytes[4];
    std::vector<std::thread> bg_ths;
    auto start_bg_ce = [&](int sleep_us) {
        bg_stop.store(false); bg_in_win.store(false);
        for (int g = 0; g < NGPU; ++g) bg_bytes[g].store(0);
        bg_ths.clear();
        for (int g = 0; g < NGPU; ++g) {
            bg_ths.emplace_back([&, g, sleep_us]() {
                CHECK_CUDA(cudaSetDevice(g)); int p = g ^ 1;
                while (!bg_stop.load(std::memory_order_relaxed)) {
                    for (int r = 0; r < 4; ++r)
                        cudaMemcpyAsync(d_p2p_dst[p], d_p2p_src[g], P2P_CHUNK, cudaMemcpyDeviceToDevice, ce_st[g]);
                    cudaStreamSynchronize(ce_st[g]);
                    if (bg_in_win.load(std::memory_order_relaxed)) bg_bytes[g].fetch_add(P2P_CHUNK * 4ULL, std::memory_order_relaxed);
                    if (sleep_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(160));
    };
    auto stop_bg = [&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(160));
        bg_stop.store(true);
        for (auto& th : bg_ths) if (th.joinable()) th.join();
        bg_ths.clear();
    };

    const size_t l2_nv4 = L2_TEST_BYTES / 16ULL;
    for (int seed : SEEDS) {
        // (i) Concurrent 6x8-SM Multi-Slice Green Contexts (48 SMs total) on 64 MB shared L2
        for (int mode_i = 0; mode_i < 2; ++mode_i) { // 0=iso, 1=ce100
            if (mode_i == 1) start_bg_ce(0);
            for (int v = 0; v < 2; ++v) { // 0=DieSkew_6x8, 1=DieBal_3+3x8
                const auto& slist = (v == 0) ? skew6 : bal6;
                DieSkewRec r;
                r.test = "multislice_48sm_gc"; r.variant = (v == 0) ? "DieSkew_6x8" : "DieBal_3+3x8";
                r.comm_mode = (mode_i == 0) ? "isolated" : "CE_100pct"; r.seed = seed;
                r.d0_sms = (v == 0) ? skew6_d0 : bal6_d0; r.d1_sms = (v == 0) ? skew6_d1 : bal6_d1;
                const int passes = 1200; // per slice -> 6 * 1200 * 64MB * 2 / ~6000 GB/s ~ 150ms
                auto t0 = std::chrono::steady_clock::now();
                for (int g = 0; g < NGPU; ++g) {
                    CHECK_CUDA(cudaSetDevice(g));
                    for (int k : slist)
                        l2_shared_work_kernel<<<16, 256, 0, (cudaStream_t)slices[k].st[g]>>>(d_l2_buf[g], l2_nv4, passes, d_sink[g]);
                }
                for (int g = 0; g < NGPU; ++g) {
                    CHECK_CUDA(cudaSetDevice(g));
                    for (int k : slist) CHECK_CU(cuStreamSynchronize(slices[k].st[g]));
                }
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                double bw = 2.0 * (double)L2_TEST_BYTES * passes * slist.size() / (ms * 1e-3) / 1e9;
                for (int g = 0; g < NGPU; ++g) { r.ms_4[g] = ms; r.bw_gbs_4[g] = bw; }
                p3b_recs.push_back(r);
            }
            if (mode_i == 1) stop_bg();
        }
        // (ii) Single-slice 8-SM Pure Die-0 vs Pure Die-1
        for (int v = 0; v < 2; ++v) {
            int sk = (v == 0) ? d0_slices[0] : d1_slices[0];
            DieSkewRec r;
            r.test = "single_slice_8sm_gc"; r.variant = (v == 0) ? "PureDie0_8SM" : "PureDie1_8SM";
            r.comm_mode = "isolated"; r.seed = seed;
            r.d0_sms = slices[sk].d0; r.d1_sms = slices[sk].d1;
            const int passes = 1600;
            cudaEvent_t e0[4], e1[4];
            for (int g = 0; g < NGPU; ++g) {
                CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventCreate(&e0[g])); CHECK_CUDA(cudaEventCreate(&e1[g]));
                cudaStream_t st = (cudaStream_t)slices[sk].st[g];
                CHECK_CUDA(cudaEventRecord(e0[g], st));
                l2_shared_work_kernel<<<32, 256, 0, st>>>(d_l2_buf[g], l2_nv4, passes, d_sink[g]);
                CHECK_CUDA(cudaEventRecord(e1[g], st));
            }
            for (int g = 0; g < NGPU; ++g) {
                float ms = 0; CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventSynchronize(e1[g]));
                CHECK_CUDA(cudaEventElapsedTime(&ms, e0[g], e1[g]));
                r.ms_4[g] = ms; r.bw_gbs_4[g] = 2.0 * (double)L2_TEST_BYTES * passes / (ms * 1e-3) / 1e9;
                CHECK_CUDA(cudaEventDestroy(e0[g])); CHECK_CUDA(cudaEventDestroy(e1[g]));
            }
            p3b_recs.push_back(r);
        }
        // (iii) SMID-gated 64-SM Pure-Die-0 (64/0) vs Die-Balanced (32/32)
        for (int mode_i = 0; mode_i < 2; ++mode_i) {
            if (mode_i == 1) start_bg_ce(0);
            for (int v = 0; v < 2; ++v) {
                DieSkewRec r;
                r.test = "smid_gated_64sm"; r.variant = (v == 0) ? "PureDie0_64SM" : "DieBal_32_32SM";
                r.comm_mode = (mode_i == 0) ? "isolated" : "CE_100pct"; r.seed = seed;
                r.d0_sms = (v == 0) ? c_d0 : c_b0; r.d1_sms = (v == 0) ? 0 : c_b1;
                const int passes = 6000;
                cudaEvent_t e0[4], e1[4];
                int dyn_smem = std::min(160 * 1024, (max_smem_sm / 2) + 4096);
                CHECK_CUDA(cudaFuncSetAttribute(smid_gated_l2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
                for (int g = 0; g < NGPU; ++g) {
                    CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventCreate(&e0[g])); CHECK_CUDA(cudaEventCreate(&e1[g]));
                    cudaStream_t st = (cudaStream_t)gcs["S152_cosched8"].st_comp[g];
                    CHECK_CUDA(cudaMemsetAsync(d_act_cnt[g], 0, 4, st));
                    CHECK_CUDA(cudaEventRecord(e0[g], st));
                    smid_gated_l2_kernel<<<152, 256, dyn_smem, st>>>(
                        d_l2_buf[g], l2_nv4, passes, (v == 0) ? d_bm_d0[g] : d_bm_bal[g], d_act_cnt[g], d_sink[g]);
                    CHECK_CUDA(cudaEventRecord(e1[g], st));
                }
                for (int g = 0; g < NGPU; ++g) {
                    float ms = 0; CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventSynchronize(e1[g]));
                    CHECK_CUDA(cudaEventElapsedTime(&ms, e0[g], e1[g]));
                    r.ms_4[g] = ms; r.bw_gbs_4[g] = 2.0 * (double)L2_TEST_BYTES * passes / (ms * 1e-3) / 1e9;
                    CHECK_CUDA(cudaEventDestroy(e0[g])); CHECK_CUDA(cudaEventDestroy(e1[g]));
                }
                p3b_recs.push_back(r);
            }
            if (mode_i == 1) stop_bg();
        }
    }

    // =========================================================================
    // PILLAR 3C: Disjoint GC SM-P2P vs Zero-SM CE (matched BW & full) vs NVLS
    // =========================================================================
    printf("=== Running Pillar 3C: Disjoint GC SM-P2P vs Zero-SM CE vs NVLS ===\n");
    // Setup NVLS for 3C
    CUmemGenericAllocationHandle mcH = 0, pH[4] = {};
    CUdeviceptr mcVA[4] = {}, ucVA[4] = {};
    NvlsBar nbars{};
    size_t mc_sz = 0;
    bool nvls_ok = false;
    {
        CUmulticastObjectProp mp{}; mp.numDevices = NGPU; size_t gran = 0;
        if (cuMulticastGetGranularity(&gran, &mp, CU_MULTICAST_GRANULARITY_RECOMMENDED) == CUDA_SUCCESS && gran > 0) {
            mc_sz = ((64ULL * 1024 * 1024 + gran - 1) / gran) * gran;
            mp.size = mc_sz;
            if (cuMulticastCreate(&mcH, &mp) == CUDA_SUCCESS) {
                nvls_ok = true;
                for (int g = 0; g < NGPU; ++g) { CUdevice d; cuDeviceGet(&d, g); if (cuMulticastAddDevice(mcH, d) != CUDA_SUCCESS) nvls_ok = false; }
                for (int g = 0; g < NGPU && nvls_ok; ++g) {
                    CHECK_CUDA(cudaSetDevice(g));
                    CUmemAllocationProp ap{}; ap.type = CU_MEM_ALLOCATION_TYPE_PINNED; ap.location.type = CU_MEM_LOCATION_TYPE_DEVICE; ap.location.id = g;
                    if (cuMemCreate(&pH[g], mc_sz, &ap, 0) != CUDA_SUCCESS) {
                        ap.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
                        if (cuMemCreate(&pH[g], mc_sz, &ap, 0) != CUDA_SUCCESS) { nvls_ok = false; break; }
                    }
                    if (cuMulticastBindMem(mcH, 0, pH[g], 0, mc_sz, 0) != CUDA_SUCCESS) { nvls_ok = false; break; }
                    CUmemAccessDesc acc{}; acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE; acc.location.id = g; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    CHECK_CU(cuMemAddressReserve(&ucVA[g], mc_sz, gran, 0, 0)); CHECK_CU(cuMemMap(ucVA[g], mc_sz, 0, pH[g], 0)); CHECK_CU(cuMemSetAccess(ucVA[g], mc_sz, &acc, 1));
                    CHECK_CU(cuMemAddressReserve(&mcVA[g], mc_sz, gran, 0, 0)); CHECK_CU(cuMemMap(mcVA[g], mc_sz, 0, mcH, 0)); CHECK_CU(cuMemSetAccess(mcVA[g], mc_sz, &acc, 1));
                    CHECK_CUDA(cudaMalloc(&nbars.enter[g], 64 * 4 * sizeof(uint32_t))); CHECK_CUDA(cudaMemset(nbars.enter[g], 0, 64 * 4 * sizeof(uint32_t)));
                    CHECK_CUDA(cudaMalloc(&nbars.exit[g],  64 * 4 * sizeof(uint32_t))); CHECK_CUDA(cudaMemset(nbars.exit[g],  0, 64 * 4 * sizeof(uint32_t)));
                }
            }
        }
    }
    std::atomic<uint32_t> nvls_step{0};

    auto run_3c_trial = [&](const std::string& comm_mode, const GcEntry& gc, bool is2, int seed, int ce_sleep_us) -> P3Trial {
        P3Trial tr;
        tr.subtest = "3C_engine_compare"; tr.gc_label = gc.label; tr.kernel = is2 ? "2Sm" : "1Sm"; tr.comm_mode = comm_mode;
        tr.K = 8192; tr.s_comp = gc.s_comp; tr.s_comm = gc.s_comm; tr.cosched_align = gc.cosched_align; tr.seed = seed;
        int iters = cutlass_iters[{8192, is2 ? 1 : 0}];

        bg_stop.store(false); bg_in_win.store(false);
        for (int g = 0; g < NGPU; ++g) bg_bytes[g].store(0);
        bg_ths.clear();
        if (comm_mode == "GC_SMP2P") {
            const size_t nv4 = P2P_CHUNK / 16ULL;
            int nb = std::max(8, gc.s_comm);
            for (int g = 0; g < NGPU; ++g) {
                bg_ths.emplace_back([&, g, nv4, nb]() {
                    CHECK_CUDA(cudaSetDevice(g)); int p = g ^ 1;
                    cudaStream_t cs = (cudaStream_t)gc.st_comm[g];
                    while (!bg_stop.load(std::memory_order_relaxed)) {
                        sm_p2p_comm_kernel<<<nb, 512, 0, cs>>>((const uint4*)d_p2p_src[g], (uint4*)d_p2p_dst[p], nv4, 4);
                        cudaStreamSynchronize(cs);
                        if (bg_in_win.load(std::memory_order_relaxed)) bg_bytes[g].fetch_add(P2P_CHUNK * 4ULL, std::memory_order_relaxed);
                    }
                });
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(160));
        } else if (comm_mode == "ZeroSM_CE_full" || comm_mode == "ZeroSM_CE_matched") {
            start_bg_ce(ce_sleep_us);
        } else if (comm_mode == "NVLS_GC" || comm_mode == "NVLS_unpart") {
            if (nvls_ok) {
                const size_t nv4 = mc_sz / 16ULL;
                bool use_gc_st = (comm_mode == "NVLS_GC" && gc.st_comm[0] != nullptr);
                bg_ths.emplace_back([&, nv4, use_gc_st]() {
                    while (!bg_stop.load(std::memory_order_relaxed)) {
                        uint32_t stp = nvls_step.fetch_add(1) + 1;
                        for (int g = 0; g < NGPU; ++g) {
                            cudaSetDevice(g);
                            cudaStream_t s = use_gc_st ? (cudaStream_t)gc.st_comm[g] : ce_st[g];
                            p3_nvls_ar<<<16, 512, 0, s>>>((uint4*)mcVA[g], nv4, g, stp, nbars);
                        }
                        for (int g = 0; g < NGPU; ++g) {
                            cudaSetDevice(g);
                            cudaStream_t s = use_gc_st ? (cudaStream_t)gc.st_comm[g] : ce_st[g];
                            cudaStreamSynchronize(s);
                        }
                        if (bg_in_win.load(std::memory_order_relaxed)) {
                            for (int g = 0; g < NGPU; ++g) bg_bytes[g].fetch_add(mc_sz, std::memory_order_relaxed);
                        }
                    }
                });
                std::this_thread::sleep_for(std::chrono::milliseconds(160));
            }
        }

        cudaEvent_t e0[4], e1[4];
        for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventCreate(&e0[g])); CHECK_CUDA(cudaEventCreate(&e1[g])); }
        double t0 = nvml.now_ms();
        auto wt0 = std::chrono::steady_clock::now();
        bg_in_win.store(true);
        for (int g = 0; g < NGPU; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            auto ring = get_B_ring(g, 8192);
            cudaStream_t s = (cudaStream_t)gc.st_comp[g];
            CHECK_CUDA(cudaEventRecord(e0[g], s));
            if (is2) run_cutlass_ring<Gemm2Cta>(g, gc.s_comp, M, N, 8192, dA[g], ring, dC[g], dWS[g], WS_BYTES, s, iters);
            else     run_cutlass_ring<Gemm1Cta>(g, gc.s_comp, M, N, 8192, dA[g], ring, dC[g], dWS[g], WS_BYTES, s, iters);
            CHECK_CUDA(cudaEventRecord(e1[g], s));
        }
        for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventSynchronize(e1[g])); }
        double win_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wt0).count();
        bg_in_win.store(false);
        double t1 = nvml.now_ms();
        if (comm_mode != "isolated") stop_bg();

        auto nst = nvml.summarize_window(t0, t1);
        for (int g = 0; g < NGPU; ++g) {
            float ms = 0; CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventElapsedTime(&ms, e0[g], e1[g]));
            tr.ms_4[g] = ms;
            tr.tflops_4[g] = (2.0 * M * N * 8192.0 * iters) / (ms * 1e-3) / 1e12;
            tr.comm_bidir_4[g] = (win_s > 0) ? (2.0 * (double)bg_bytes[g].load() / win_s / 1e9) : 0.0;
            tr.sm_clk_4[g] = nst[g].mean_sm_clock_mhz;
            tr.power_4[g] = nst[g].mean_power_w;
            CHECK_CUDA(cudaEventDestroy(e0[g])); CHECK_CUDA(cudaEventDestroy(e1[g]));
        }
        nvml.clear();
        return tr;
    };

    // Calibrate CE sleep_us to match GC_136_16 SM-P2P BW (~950-1100 GB/s)
    // 4 x 64MB = 256 MB takes ~340 us at 750 GB/s unidir -> adding ~140 us sleep paces to ~1050 GB/s bidir!
    int matched_ce_sleep_us = 140;
    for (int seed : SEEDS) {
        for (bool is2 : {false, true}) {
            p3c_trials.push_back(run_3c_trial("isolated",         gcs["S152_cosched8"], is2, seed, 0));
            p3c_trials.push_back(run_3c_trial("GC_SMP2P",         gcs["S136_cosched8"], is2, seed, 0));
            p3c_trials.push_back(run_3c_trial("GC_SMP2P",         gcs["S120_cosched8"], is2, seed, 0));
            p3c_trials.push_back(run_3c_trial("ZeroSM_CE_matched",gcs["S152_cosched8"], is2, seed, matched_ce_sleep_us));
            p3c_trials.push_back(run_3c_trial("ZeroSM_CE_full",   gcs["S152_cosched8"], is2, seed, 0));
            if (nvls_ok) {
                p3c_trials.push_back(run_3c_trial("NVLS_GC",      gcs["S136_cosched8"], is2, seed, 0));
                p3c_trials.push_back(run_3c_trial("NVLS_unpart",  gcs["S152_cosched8"], is2, seed, 0));
            }
        }
    }

    // Write artifacts/p3_green_ctx_disentanglement.json
    auto dump_p3 = [](std::ofstream& f, const std::vector<P3Trial>& v) {
        f << "[\n";
        for (size_t i = 0; i < v.size(); ++i) {
            const auto& t = v[i];
            f << "    {\"subtest\":\"" << t.subtest << "\",\"gc\":\"" << t.gc_label << "\",\"kernel\":\"" << t.kernel
              << "\",\"comm_mode\":\"" << t.comm_mode << "\",\"K\":" << t.K << ",\"s_comp\":" << t.s_comp
              << ",\"s_comm\":" << t.s_comm << ",\"cosched_align\":" << t.cosched_align << ",\"seed\":" << t.seed
              << ",\"per_gpu\":[";
            for (int g = 0; g < 4; ++g) {
                f << "{\"g\":" << g << ",\"ms\":" << t.ms_4[g] << ",\"tflops\":" << t.tflops_4[g]
                  << ",\"comm_bidir_gbs\":" << t.comm_bidir_4[g] << ",\"sm_clk\":" << t.sm_clk_4[g]
                  << ",\"power_w\":" << t.power_4[g] << "}" << (g < 3 ? "," : "");
            }
            f << "]}" << (i + 1 < v.size() ? "," : "") << "\n";
        }
        f << "  ]";
    };

    {
        std::ofstream f(out_dir + "/p3_green_ctx_disentanglement.json");
        f << std::fixed << std::setprecision(4);
        f << "{\n";
        f << "  \"multi_sm_merge_rc\": " << multi_merge_rc << ",\n";
        f << "  \"nvls_available_in_p3\": " << (nvls_ok ? "true" : "false") << ",\n";
        f << "  \"gc_smid_maps\": {\n";
        size_t gi = 0;
        for (const auto& kv : gcs) {
            const auto& e = kv.second;
            f << "    \"" << kv.first << "\": {\"s_comp\":" << e.s_comp << ",\"s_comm\":" << e.s_comm
              << ",\"cosched_align\":" << e.cosched_align << ",\"d0_comp\":" << e.d0_comp << ",\"d1_comp\":" << e.d1_comp
              << ",\"smids_comp\":[";
            for (size_t k = 0; k < e.smids_comp.size(); ++k) f << e.smids_comp[k] << (k + 1 < e.smids_comp.size() ? "," : "");
            f << "]}" << (++gi < gcs.size() ? "," : "") << "\n";
        }
        f << "  },\n";
        f << "  \"slices_19x8\": [\n";
        for (int k = 0; k < n_slices; ++k) {
            f << "    {\"slice\":" << k << ",\"d0\":" << slices[k].d0 << ",\"d1\":" << slices[k].d1 << ",\"smids\":[";
            for (size_t j = 0; j < slices[k].smids.size(); ++j) f << slices[k].smids[j] << (j + 1 < slices[k].smids.size() ? "," : "");
            f << "]}" << (k + 1 < n_slices ? "," : "") << "\n";
        }
        f << "  ],\n";
        f << "  \"p3a_trials\": "; dump_p3(f, p3a_trials); f << ",\n";
        f << "  \"p3b_die_skew_trials\": [\n";
        for (size_t i = 0; i < p3b_recs.size(); ++i) {
            const auto& r = p3b_recs[i];
            f << "    {\"test\":\"" << r.test << "\",\"variant\":\"" << r.variant << "\",\"comm_mode\":\"" << r.comm_mode
              << "\",\"seed\":" << r.seed << ",\"d0_sms\":" << r.d0_sms << ",\"d1_sms\":" << r.d1_sms
              << ",\"ms_4\":[" << r.ms_4[0] << "," << r.ms_4[1] << "," << r.ms_4[2] << "," << r.ms_4[3] << "]"
              << ",\"bw_gbs_4\":[" << r.bw_gbs_4[0] << "," << r.bw_gbs_4[1] << "," << r.bw_gbs_4[2] << "," << r.bw_gbs_4[3] << "]}"
              << (i + 1 < p3b_recs.size() ? "," : "") << "\n";
        }
        f << "  ],\n";
        f << "  \"p3c_trials\": "; dump_p3(f, p3c_trials); f << "\n";
        f << "}\n";
    }

    nvml.stop();
    printf("Pillar 3 completed cleanly (%zu 3A + %zu 3B + %zu 3C trials)!\n", p3a_trials.size(), p3b_recs.size(), p3c_trials.size());
    return 0;
}
