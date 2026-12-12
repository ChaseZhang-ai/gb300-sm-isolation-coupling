#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <pthread.h>
#include <sched.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <atomic>
#include <thread>
#include <vector>
#include <chrono>

#define CHECK_C(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { fprintf(stderr, "[libce_nvls] CUDA err %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(err_), (int)err_); return -1; } \
} while(0)

#define CHECK_CU_RET(call) do { \
    CUresult err_ = (call); \
    if (err_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorString(err_, &s_); fprintf(stderr, "[libce_nvls] CU err %s:%d: %s (%d)\n", __FILE__, __LINE__, s_ ? s_ : "unknown", (int)err_); return -1; } \
} while(0)

// =========================================================================
// 1. SM-P2P kernel (16-SM / configurable)
// =========================================================================
__global__ void p2p_sm_copy_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec4, int passes) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = __ldcg(&src[i]);
            __stcs(&dst[i], v);
        }
    }
}

// =========================================================================
// 2. Genuine Blackwell/Hopper NVLS Hardware Multicast AllReduce (BF16)
//    Uses inline PTX multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2
//    and multimem.st.relaxed.sys.global.v4.f32
// =========================================================================
struct NvlsBarPtrs {
    uint32_t* enter_flags[4];
    uint32_t* exit_flags[4];
};

__global__ void nvls_allreduce_bf16_kernel(
    uint4* __restrict__ mc_ptr,
    size_t n_vec4,
    int gpu_id,
    uint32_t step_val,
    NvlsBarPtrs bars)
{
    const int b = blockIdx.x;
    // Entry 4-GPU barrier per block (gridDim.x <= 16 -> guaranteed co-resident)
    if (threadIdx.x == 0) {
        __threadfence_system();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* remote_flag = &bars.enter_flags[p][b * 4 + gpu_id];
            asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(remote_flag), "r"(step_val) : "memory");
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* local_flag = &bars.enter_flags[gpu_id][b * 4 + p];
            uint32_t v = 0;
            do {
                asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(local_flag) : "memory");
            } while (v < step_val);
        }
    }
    __syncthreads();

    // Each GPU owns 1/4 of the tensor and executes in-switch ld_reduce + multicast st
    size_t chunk = (n_vec4 + 3ULL) / 4ULL;
    size_t start = (size_t)gpu_id * chunk;
    size_t end = start + chunk;
    if (end > n_vec4) end = n_vec4;

    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = start + tid; idx < end; idx += stride) {
        uint64_t addr = (uint64_t)(mc_ptr + idx);
        uint32_t r0, r1, r2, r3;
        asm volatile(
            "multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
            : "l"(addr)
            : "memory");
        asm volatile(
            "multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
            :
            : "l"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
            : "memory");
    }

    __syncthreads();
    // Exit 4-GPU barrier per block
    if (threadIdx.x == 0) {
        __threadfence_system();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* remote_flag = &bars.exit_flags[p][b * 4 + gpu_id];
            asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(remote_flag), "r"(step_val) : "memory");
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* local_flag = &bars.exit_flags[gpu_id][b * 4 + p];
            uint32_t v = 0;
            do {
                asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(local_flag) : "memory");
            } while (v < step_val);
        }
    }
}

// =========================================================================
// 3. Direct 4-GPU SM-P2P AllReduce (BF16) for Static-GreenContext (16 SMs)
// =========================================================================
struct FourPtrs {
    const __nv_bfloat162* src[4];
    __nv_bfloat162* dst[4];
};

__global__ void sm_p2p_allreduce_bf16_kernel(
    FourPtrs ptrs,
    size_t n_bf16x2,
    int gpu_id,
    uint32_t step_val,
    NvlsBarPtrs bars)
{
    const int b = blockIdx.x;
    if (threadIdx.x == 0) {
        __threadfence_system();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* rf = &bars.enter_flags[p][b * 4 + gpu_id];
            asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(rf), "r"(step_val) : "memory");
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* lf = &bars.enter_flags[gpu_id][b * 4 + p];
            uint32_t v = 0;
            do { asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(lf) : "memory"); } while (v < step_val);
        }
    }
    __syncthreads();

    size_t chunk = (n_bf16x2 + 3ULL) / 4ULL;
    size_t start = (size_t)gpu_id * chunk;
    size_t end = start + chunk;
    if (end > n_bf16x2) end = n_bf16x2;

    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = start + tid; i < end; i += stride) {
        float2 acc = __bfloat1622float2(ptrs.src[0][i]);
        float2 v1  = __bfloat1622float2(ptrs.src[1][i]);
        float2 v2  = __bfloat1622float2(ptrs.src[2][i]);
        float2 v3  = __bfloat1622float2(ptrs.src[3][i]);
        acc.x = acc.x + v1.x + v2.x + v3.x;
        acc.y = acc.y + v1.y + v2.y + v3.y;
        __nv_bfloat162 out = __float22bfloat162_rn(acc);
        ptrs.dst[0][i] = out;
        ptrs.dst[1][i] = out;
        ptrs.dst[2][i] = out;
        ptrs.dst[3][i] = out;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* rf = &bars.exit_flags[p][b * 4 + gpu_id];
            asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(rf), "r"(step_val) : "memory");
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t* lf = &bars.exit_flags[gpu_id][b * 4 + p];
            uint32_t v = 0;
            do { asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(lf) : "memory"); } while (v < step_val);
        }
    }
}

// Local 4-way BF16 reduce-sum on 1/4 shard (used with 0-SM CE Ring AllReduce)
__global__ void local_reduce4_bf16_kernel(
    __nv_bfloat162* __restrict__ out,
    const __nv_bfloat162* __restrict__ a,
    const __nv_bfloat162* __restrict__ b,
    const __nv_bfloat162* __restrict__ c,
    const __nv_bfloat162* __restrict__ d,
    size_t n_bf16x2)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n_bf16x2; i += stride) {
        float2 fa = __bfloat1622float2(a[i]);
        float2 fb = __bfloat1622float2(b[i]);
        float2 fc = __bfloat1622float2(c[i]);
        float2 fd = __bfloat1622float2(d[i]);
        fa.x += fb.x + fc.x + fd.x;
        fa.y += fb.y + fc.y + fd.y;
        out[i] = __float22bfloat162_rn(fa);
    }
}

namespace {
constexpr int NGPU = 4;
constexpr size_t CHUNK_BYTES = 64ULL * 1024 * 1024;
constexpr size_t PACE_CHUNK_BYTES = 16ULL * 1024 * 1024;
constexpr int GRAPH_REPS = 16;
constexpr int MAX_BAR_BLOCKS = 64;

void* g_src[NGPU][NGPU] = {};
void* g_dst[NGPU][NGPU] = {};
cudaStream_t g_st[NGPU][NGPU] = {};
cudaGraph_t g_graph_pair[NGPU] = {};
cudaGraphExec_t g_gexec_pair[NGPU] = {};

// NVLS Multicast state (64 MB buffer aligned to MC granularity)
bool g_nvls_ready = false;
CUmemGenericAllocationHandle g_mc_handle = 0;
CUmemGenericAllocationHandle g_phys_handles[NGPU] = {};
CUdeviceptr g_mc_va[NGPU] = {};
CUdeviceptr g_uc_va[NGPU] = {};
size_t g_mc_size = 0;
NvlsBarPtrs g_nvls_bars{};
NvlsBarPtrs g_smp2p_bars{};
std::atomic<uint32_t> g_nvls_step{0};
std::atomic<uint32_t> g_smp2p_step{0};
cudaStream_t g_nvls_st[NGPU] = {};

// CE Ring AllReduce staging buffers (64 MB per GPU x 4 slots)
void* g_ce_ar_stage[NGPU][4] = {};
cudaEvent_t g_ce_ev[NGPU][4] = {};
cudaStream_t g_ce_ar_st[NGPU] = {};

// Background worker state
std::atomic<bool> g_stop{false};
std::atomic<bool> g_in_win{false};
std::atomic<uint64_t> g_tx_bytes[NGPU];
std::atomic<uint64_t> g_rx_bytes[NGPU];
std::vector<std::thread> g_workers;
int g_active_mode = 0;
int g_pace_sleep_us = 0;
int g_nvls_blocks = 16;
bool g_inited = false;

// Pillar 2C Socket-0 CPU Burn state
std::atomic<bool> g_cpu_burn_stop{false};
std::vector<std::thread> g_cpu_burn_threads;
volatile double g_cpu_burn_sink = 0.0;

int init_nvls_internal() {
    if (g_nvls_ready) return 0;
    CHECK_CU_RET(cuInit(0));
    CUmulticastObjectProp mcProp{};
    mcProp.numDevices = NGPU;
    size_t gran = 0;
    CHECK_CU_RET(cuMulticastGetGranularity(&gran, &mcProp, CU_MULTICAST_GRANULARITY_RECOMMENDED));
    if (gran == 0) gran = 2ULL * 1024 * 1024;
    size_t want = 64ULL * 1024 * 1024;
    g_mc_size = ((want + gran - 1) / gran) * gran;
    mcProp.size = g_mc_size;
    CHECK_CU_RET(cuMulticastCreate(&g_mc_handle, &mcProp));

    for (int g = 0; g < NGPU; ++g) {
        CUdevice dev;
        CHECK_CU_RET(cuDeviceGet(&dev, g));
        CHECK_CU_RET(cuMulticastAddDevice(g_mc_handle, dev));
    }

    for (int g = 0; g < NGPU; ++g) {
        CHECK_C(cudaSetDevice(g));
        CUdevice dev;
        CHECK_CU_RET(cuDeviceGet(&dev, g));

        CUmemAllocationProp allocProp{};
        allocProp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        allocProp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        allocProp.location.id = g;
        allocProp.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;

        size_t alloc_gran = 0;
        CHECK_CU_RET(cuMemGetAllocationGranularity(&alloc_gran, &allocProp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        if (alloc_gran > gran && (g_mc_size % alloc_gran) != 0) {
            fprintf(stderr, "[libce_nvls] alloc_gran=%zu > mc_gran=%zu\n", alloc_gran, gran);
        }
        CUresult cr = cuMemCreate(&g_phys_handles[g], g_mc_size, &allocProp, 0);
        if (cr != CUDA_SUCCESS) {
            allocProp.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
            CHECK_CU_RET(cuMemCreate(&g_phys_handles[g], g_mc_size, &allocProp, 0));
        }
        CHECK_CU_RET(cuMulticastBindMem(g_mc_handle, 0, g_phys_handles[g], 0, g_mc_size, 0));

        // Map unicast VA
        CHECK_CU_RET(cuMemAddressReserve(&g_uc_va[g], g_mc_size, gran, 0, 0));
        CHECK_CU_RET(cuMemMap(g_uc_va[g], g_mc_size, 0, g_phys_handles[g], 0));
        CUmemAccessDesc ucAcc{};
        ucAcc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        ucAcc.location.id = g;
        ucAcc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CHECK_CU_RET(cuMemSetAccess(g_uc_va[g], g_mc_size, &ucAcc, 1));

        // Map multicast VA
        CHECK_CU_RET(cuMemAddressReserve(&g_mc_va[g], g_mc_size, gran, 0, 0));
        CHECK_CU_RET(cuMemMap(g_mc_va[g], g_mc_size, 0, g_mc_handle, 0));
        CUmemAccessDesc mcAcc{};
        mcAcc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        mcAcc.location.id = g;
        mcAcc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CHECK_CU_RET(cuMemSetAccess(g_mc_va[g], g_mc_size, &mcAcc, 1));

        // Barrier flags
        CHECK_C(cudaMalloc(&g_nvls_bars.enter_flags[g], MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));
        CHECK_C(cudaMalloc(&g_nvls_bars.exit_flags[g],  MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));
        CHECK_C(cudaMemset(g_nvls_bars.enter_flags[g], 0, MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));
        CHECK_C(cudaMemset(g_nvls_bars.exit_flags[g],  0, MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));

        CHECK_C(cudaMalloc(&g_smp2p_bars.enter_flags[g], MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));
        CHECK_C(cudaMalloc(&g_smp2p_bars.exit_flags[g],  MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));
        CHECK_C(cudaMemset(g_smp2p_bars.enter_flags[g], 0, MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));
        CHECK_C(cudaMemset(g_smp2p_bars.exit_flags[g],  0, MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));

        CHECK_C(cudaStreamCreateWithFlags(&g_nvls_st[g], cudaStreamNonBlocking));
    }
    g_nvls_ready = true;
    return 0;
}

} // namespace

extern "C" {

// Mode constants:
// 0 = OFF
// 1 = CE_BIDIR_FULL (paired 0<->1, 2<->3 CUDA Graph, ~1430-1490 GB/s)
// 2 = CE_BIDIR_HALF (paced paired bidir ~745 GB/s aggregate)
// 3 = CE_BIDIR_25   (paced paired bidir ~370 GB/s aggregate)
// 4 = CE_UNIDIR_A   (0->1, 2->3: GPUs 0,2 pure TX ~745 GB/s, GPUs 1,3 pure RX ~745 GB/s)
// 5 = CE_UNIDIR_B   (1->0, 3->2: GPUs 1,3 pure TX ~745 GB/s, GPUs 0,2 pure RX ~745 GB/s)
// 6 = CE_FULLMESH_3STREAM (all 4 GPUs x 3 streams simultaneously)
// 7 = SM_P2P_16SM   (paired 16-SM P2P copy)
// 8 = NVLS_MULTIMEM (4-GPU hardware NVLS multimem.ld_reduce + multimem.st AllReduce)

int ce_init() {
    if (g_inited) return 0;
    for (int g = 0; g < NGPU; ++g) {
        g_tx_bytes[g].store(0);
        g_rx_bytes[g].store(0);
        CHECK_C(cudaSetDevice(g));
        for (int p = 0; p < NGPU; ++p) if (p != g) {
            cudaError_t pe = cudaDeviceEnablePeerAccess(p, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CHECK_C(pe);
            cudaGetLastError();
            CHECK_C(cudaMalloc(&g_src[g][p], CHUNK_BYTES));
            CHECK_C(cudaMemset(g_src[g][p], 0x41 + g, CHUNK_BYTES));
            CHECK_C(cudaMalloc(&g_dst[g][p], CHUNK_BYTES));
            CHECK_C(cudaMemset(g_dst[g][p], 0x00, CHUNK_BYTES));
            CHECK_C(cudaStreamCreateWithFlags(&g_st[g][p], cudaStreamNonBlocking));
        }
        // CE Ring AllReduce staging buffers (16 MB x 4 = 64 MB per GPU)
        for (int s = 0; s < 4; ++s) {
            CHECK_C(cudaMalloc(&g_ce_ar_stage[g][s], 16ULL * 1024 * 1024));
            CHECK_C(cudaEventCreateWithFlags(&g_ce_ev[g][s], cudaEventDisableTiming));
        }
        CHECK_C(cudaStreamCreateWithFlags(&g_ce_ar_st[g], cudaStreamNonBlocking));
    }

    // Paired CUDA Graphs (g -> g^1)
    for (int g = 0; g < NGPU; ++g) {
        int peer = g ^ 1;
        CHECK_C(cudaSetDevice(g));
        CHECK_C(cudaStreamBeginCapture(g_st[g][peer], cudaStreamCaptureModeThreadLocal));
        for (int r = 0; r < GRAPH_REPS; ++r) {
            CHECK_C(cudaMemcpyAsync(g_dst[peer][g], g_src[g][peer], CHUNK_BYTES, cudaMemcpyDeviceToDevice, g_st[g][peer]));
        }
        CHECK_C(cudaStreamEndCapture(g_st[g][peer], &g_graph_pair[g]));
        CHECK_C(cudaGraphInstantiate(&g_gexec_pair[g], g_graph_pair[g], 0));
    }

    int nvls_rc = init_nvls_internal();
    if (nvls_rc != 0) {
        fprintf(stderr, "[libce_nvls] WARNING: NVLS init returned %d\n", nvls_rc);
    }
    g_inited = true;
    return 0;
}

int nvls_is_ready() { return g_nvls_ready ? 1 : 0; }
size_t nvls_buffer_bytes() { return g_mc_size; }
uint64_t nvls_get_unicast_ptr(int g) { return (g >= 0 && g < NGPU) ? (uint64_t)g_uc_va[g] : 0ULL; }

void ce_set_pace_sleep_us(int us) { g_pace_sleep_us = us; }
void ce_set_nvls_blocks(int nb) { if (nb >= 1 && nb <= MAX_BAR_BLOCKS) g_nvls_blocks = nb; }

// Verify NVLS BF16 AllReduce numerical correctness against exact expected sum
int nvls_verify_correctness(double* out_max_abs_err) {
    if (!g_inited) { if (ce_init() != 0) return -1; }
    if (!g_nvls_ready) return -2;
    const size_t n_bf16 = 8192ULL * 1024ULL; // 16 MB BF16
    const size_t n_vec4 = (n_bf16 * 2ULL) / 16ULL;
    std::vector<__nv_bfloat16> h_buf(n_bf16);
    for (int g = 0; g < NGPU; ++g) {
        CHECK_C(cudaSetDevice(g));
        for (size_t i = 0; i < n_bf16; ++i) {
            float v = (float)(g + 1) + 0.125f * (float)(i % 8);
            h_buf[i] = __float2bfloat16(v);
        }
        CHECK_C(cudaMemcpy((void*)g_uc_va[g], h_buf.data(), n_bf16 * 2ULL, cudaMemcpyHostToDevice));
        CHECK_C(cudaDeviceSynchronize());
    }
    uint32_t step = g_nvls_step.fetch_add(1) + 1;
    for (int g = 0; g < NGPU; ++g) {
        CHECK_C(cudaSetDevice(g));
        nvls_allreduce_bf16_kernel<<<16, 512, 0, g_nvls_st[g]>>>((uint4*)g_mc_va[g], n_vec4, g, step, g_nvls_bars);
    }
    for (int g = 0; g < NGPU; ++g) {
        CHECK_C(cudaSetDevice(g));
        CHECK_C(cudaStreamSynchronize(g_nvls_st[g]));
    }
    double max_err = 0.0;
    for (int g = 0; g < NGPU; ++g) {
        CHECK_C(cudaSetDevice(g));
        CHECK_C(cudaMemcpy(h_buf.data(), (void*)g_uc_va[g], n_bf16 * 2ULL, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n_bf16; i += 97) {
            float expected = 10.0f + 4.0f * 0.125f * (float)(i % 8);
            float got = __bfloat162float(h_buf[i]);
            double e = fabs((double)got - (double)expected);
            if (e > max_err) max_err = e;
        }
    }
    if (out_max_abs_err) *out_max_abs_err = max_err;
    return (max_err < 1e-2) ? 0 : -3;
}

int ce_start(int mode, int pre_ms) {
    if (!g_inited) { if (ce_init() != 0) return -1; }
    g_active_mode = mode;
    if (mode == 0) return 0;
    g_stop.store(false);
    g_in_win.store(false);
    for (int g = 0; g < NGPU; ++g) { g_tx_bytes[g].store(0); g_rx_bytes[g].store(0); }
    g_workers.clear();
    const size_t nv4 = CHUNK_BYTES / sizeof(uint4);

    if (mode == 8) {
        // NVLS multimem background AllReduce engine (synchronized lockstep across all 4 GPUs!)
        if (!g_nvls_ready) return -2;
        const size_t n_bytes = g_mc_size; // 64 MB
        const size_t n_vec4 = n_bytes / 16ULL;
        const int nb = g_nvls_blocks;
        const int sleep_us = g_pace_sleep_us;
        g_workers.emplace_back([n_bytes, n_vec4, nb, sleep_us]() {
            while (!g_stop.load(std::memory_order_relaxed)) {
                uint32_t step = g_nvls_step.fetch_add(1) + 1;
                for (int g = 0; g < NGPU; ++g) {
                    cudaSetDevice(g);
                    nvls_allreduce_bf16_kernel<<<nb, 512, 0, g_nvls_st[g]>>>((uint4*)g_mc_va[g], n_vec4, g, step, g_nvls_bars);
                }
                for (int g = 0; g < NGPU; ++g) {
                    cudaSetDevice(g);
                    cudaStreamSynchronize(g_nvls_st[g]);
                }
                if (g_in_win.load(std::memory_order_relaxed)) {
                    // Each GPU sends 1x payload (TX) and receives 1x payload (RX) in NVLS AllReduce
                    // (busbw = 1.5x payload; bidir equivalent = 2.0x payload)
                    for (int g = 0; g < NGPU; ++g) {
                        g_tx_bytes[g].fetch_add(n_bytes, std::memory_order_relaxed);
                        g_rx_bytes[g].fetch_add(n_bytes, std::memory_order_relaxed);
                    }
                }
                if (sleep_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            }
        });
        if (pre_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(pre_ms));
        return 0;
    }

    for (int g = 0; g < NGPU; ++g) {
        // For UNIDIR_A: only GPUs 0, 2 transmit (0->1, 2->3)
        if (mode == 4 && (g == 1 || g == 3)) continue;
        // For UNIDIR_B: only GPUs 1, 3 transmit (1->0, 3->2)
        if (mode == 5 && (g == 0 || g == 2)) continue;

        const int sleep_us = g_pace_sleep_us;
        g_workers.emplace_back([g, mode, nv4, sleep_us]() {
            // Pin each CE worker to its own dedicated idle Socket-1 CPU (76 + g) so workers
            // NEVER inherit main thread's single-core CPU-72 affinity or touch Socket 0 (0..71)!
            {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(76 + g, &set);
                pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
            }
            cudaSetDevice(g);
            int peer = g ^ 1;
            cudaStream_t s = g_st[g][peer];
            while (!g_stop.load(std::memory_order_relaxed)) {
                if (mode == 1 || mode == 4 || mode == 5) {
                    cudaGraphLaunch(g_gexec_pair[g], s);
                    cudaStreamSynchronize(s);
                    if (g_in_win.load(std::memory_order_relaxed)) {
                        uint64_t b = (uint64_t)CHUNK_BYTES * GRAPH_REPS;
                        g_tx_bytes[g].fetch_add(b, std::memory_order_relaxed);
                        g_rx_bytes[peer].fetch_add(b, std::memory_order_relaxed);
                    }
                    if (sleep_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
                } else if (mode == 2 || mode == 3) {
                    // Paced bidirectional: 4 x 16 MB = 64 MB TX (~86 us) + sleep
                    // mode 2 (50% = ~745 GB/s agg): sleep = 1.0 * dur
                    // mode 3 (25% = ~370 GB/s agg): sleep = 3.0 * dur
                    auto tb0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < 4; ++r) {
                        cudaMemcpyAsync(g_dst[peer][g], g_src[g][peer], PACE_CHUNK_BYTES, cudaMemcpyDeviceToDevice, s);
                    }
                    cudaStreamSynchronize(s);
                    auto tb1 = std::chrono::steady_clock::now();
                    if (g_in_win.load(std::memory_order_relaxed)) {
                        uint64_t b = (uint64_t)PACE_CHUNK_BYTES * 4ULL;
                        g_tx_bytes[g].fetch_add(b, std::memory_order_relaxed);
                        g_rx_bytes[peer].fetch_add(b, std::memory_order_relaxed);
                    }
                    auto dur_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tb1 - tb0).count();
                    long long target_sleep_ns = (sleep_us > 0) ? ((long long)sleep_us * 1000LL)
                                              : ((mode == 2) ? dur_ns : (dur_ns * 3LL));
                    if (target_sleep_ns > 0) std::this_thread::sleep_for(std::chrono::nanoseconds(target_sleep_ns));
                } else if (mode == 6) {
                    // 3-peer full-mesh using 3 distinct non-blocking streams
                    for (int p = 0; p < NGPU; ++p) if (p != g) {
                        for (int r = 0; r < 4; ++r) {
                            cudaMemcpyAsync(g_dst[p][g], g_src[g][p], CHUNK_BYTES, cudaMemcpyDeviceToDevice, g_st[g][p]);
                        }
                    }
                    for (int p = 0; p < NGPU; ++p) if (p != g) {
                        cudaStreamSynchronize(g_st[g][p]);
                        if (g_in_win.load(std::memory_order_relaxed)) {
                            uint64_t b = (uint64_t)CHUNK_BYTES * 4ULL;
                            g_tx_bytes[g].fetch_add(b, std::memory_order_relaxed);
                            g_rx_bytes[p].fetch_add(b, std::memory_order_relaxed);
                        }
                    }
                } else if (mode == 7) {
                    p2p_sm_copy_kernel<<<16, 512, 0, s>>>((const uint4*)g_src[g][peer], (uint4*)g_dst[peer][g], nv4, 4);
                    cudaStreamSynchronize(s);
                    if (g_in_win.load(std::memory_order_relaxed)) {
                        uint64_t b = (uint64_t)CHUNK_BYTES * 4ULL;
                        g_tx_bytes[g].fetch_add(b, std::memory_order_relaxed);
                        g_rx_bytes[peer].fetch_add(b, std::memory_order_relaxed);
                    }
                    if (sleep_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
                }
            }
        });
    }
    if (pre_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(pre_ms));
    return 0;
}

void ce_begin_window() {
    for (int g = 0; g < NGPU; ++g) { g_tx_bytes[g].store(0); g_rx_bytes[g].store(0); }
    g_in_win.store(true);
}

void ce_end_window_dir(double window_s, double* out_tx_4, double* out_rx_4) {
    g_in_win.store(false);
    for (int g = 0; g < NGPU; ++g) {
        if (g_active_mode == 0 || window_s <= 0.0) {
            out_tx_4[g] = 0.0;
            out_rx_4[g] = 0.0;
        } else {
            out_tx_4[g] = (double)g_tx_bytes[g].load() / window_s / 1e9;
            out_rx_4[g] = (double)g_rx_bytes[g].load() / window_s / 1e9;
        }
    }
}

void ce_stop(int post_ms) {
    if (g_active_mode == 0) return;
    if (post_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(post_ms));
    g_stop.store(true);
    for (auto& th : g_workers) if (th.joinable()) th.join();
    g_workers.clear();
    g_active_mode = 0;
}

// =========================================================================
// 4. Pillar 2C: Pure User-Space 72-Thread Grace Socket-0 CPU Burn & Pinning
// =========================================================================
int pin_current_thread_cpu(int cpu_id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
}

int cpu_burn_start(int n_threads, int start_cpu) {
    if (!g_cpu_burn_threads.empty()) return 0;
    g_cpu_burn_stop.store(false);
    for (int t = 0; t < n_threads; ++t) {
        int cpu = start_cpu + t;
        g_cpu_burn_threads.emplace_back([cpu]() {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
            double a0 = 1.000001 + 1e-6 * cpu, a1 = 0.999999, a2 = 1.000003, a3 = 0.999997;
            double a4 = 1.000005, a5 = 0.999995, a6 = 1.000007, a7 = 0.999993;
            while (!g_cpu_burn_stop.load(std::memory_order_relaxed)) {
                for (int k = 0; k < 8192; ++k) {
                    a0 = a0 * 0.9999991 + 0.0000009;
                    a1 = a1 * 0.9999992 + 0.0000008;
                    a2 = a2 * 0.9999993 + 0.0000007;
                    a3 = a3 * 0.9999994 + 0.0000006;
                    a4 = a4 * 0.9999995 + 0.0000005;
                    a5 = a5 * 0.9999996 + 0.0000004;
                    a6 = a6 * 0.9999997 + 0.0000003;
                    a7 = a7 * 0.9999998 + 0.0000002;
                }
            }
            g_cpu_burn_sink = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
        });
    }
    return 0;
}

void cpu_burn_stop() {
    g_cpu_burn_stop.store(true);
    for (auto& th : g_cpu_burn_threads) if (th.joinable()) th.join();
    g_cpu_burn_threads.clear();
}

// =========================================================================
// 5. Pillar 5: Direct 4-GPU AllReduce Primitives, L2 Pinning, & Green Contexts
// =========================================================================

// 5a. NVLS Multicast AllReduce on 4 user BF16 device pointers (copies into MC buf if external,
//     or zero-copy if already at g_uc_va[g])
int p5_nvls_allreduce_bf16(uint64_t* ptrs_4, size_t num_bf16, uint64_t* streams_4, int n_blocks) {
    if (!g_nvls_ready) return -1;
    size_t bytes = num_bf16 * 2ULL;
    if (bytes > g_mc_size) return -2;
    size_t n_vec4 = (bytes + 15ULL) / 16ULL;
    bool inplace = ((CUdeviceptr)ptrs_4[0] == g_uc_va[0]);
    if (!inplace) {
        for (int g = 0; g < NGPU; ++g) {
            cudaSetDevice(g);
            cudaMemcpyAsync((void*)g_uc_va[g], (const void*)ptrs_4[g], bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)streams_4[g]);
        }
    }
    uint32_t step = g_nvls_step.fetch_add(1) + 1;
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        nvls_allreduce_bf16_kernel<<<n_blocks, 512, 0, (cudaStream_t)streams_4[g]>>>((uint4*)g_mc_va[g], n_vec4, g, step, g_nvls_bars);
    }
    if (!inplace) {
        for (int g = 0; g < NGPU; ++g) {
            cudaSetDevice(g);
            cudaMemcpyAsync((void*)ptrs_4[g], (const void*)g_uc_va[g], bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)streams_4[g]);
        }
    }
    return 0;
}

// 5b. 0-SM Copy-Engine Ring/All-Gather-Reduce-Scatter AllReduce (BF16)
//     Uses 1-peer-per-step CE copies (avoiding 3-peer serialization!) + minimal local reduce on 1/4 shard
int p5_ce_allreduce_bf16(uint64_t* ptrs_4, size_t num_bf16, uint64_t* streams_4, int pace_chunks) {
    size_t shard_elems = num_bf16 / 4ULL;
    size_t shard_bytes = shard_elems * 2ULL;
    if (shard_bytes > 16ULL * 1024 * 1024) return -2;
    if (pace_chunks < 1) pace_chunks = 1;

    // Step 0: Record readiness on each GPU's comm stream so peer reads see completed input
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        cudaEventRecord(g_ce_ev[g][0], (cudaStream_t)streams_4[g]);
    }
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        for (int p = 0; p < NGPU; ++p) if (p != g) {
            cudaStreamWaitEvent((cudaStream_t)streams_4[g], g_ce_ev[p][0], 0);
        }
    }

    // Step 1: 3 staggered 1-peer-per-step CE gather hops (each GPU g gathers shard g from peers)
    for (int hop = 1; hop <= 3; ++hop) {
        for (int g = 0; g < NGPU; ++g) {
            int src_gpu = (g + hop) % NGPU;
            cudaSetDevice(src_gpu);
            const char* src_ptr = (const char*)ptrs_4[src_gpu] + (size_t)g * shard_bytes;
            char* dst_ptr = (char*)g_ce_ar_stage[g][src_gpu];
            size_t sub = shard_bytes / (size_t)pace_chunks;
            for (int c = 0; c < pace_chunks; ++c) {
                cudaMemcpyAsync(dst_ptr + c * sub, src_ptr + c * sub, sub, cudaMemcpyDeviceToDevice, (cudaStream_t)streams_4[src_gpu]);
            }
            cudaEventRecord(g_ce_ev[src_gpu][hop], (cudaStream_t)streams_4[src_gpu]);
        }
        // Sync hop boundary across ring so only 1 peer pair is active per GPU per hop
        for (int g = 0; g < NGPU; ++g) {
            int src_gpu = (g + hop) % NGPU;
            cudaSetDevice(g);
            cudaStreamWaitEvent((cudaStream_t)streams_4[g], g_ce_ev[src_gpu][hop], 0);
        }
    }

    // Step 2: Local 4-way reduce on each GPU's own 1/4 shard (8 blocks -> minimal SM footprint)
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        __nv_bfloat162* self_shard = (__nv_bfloat162*)((char*)ptrs_4[g] + (size_t)g * shard_bytes);
        const __nv_bfloat162* s0 = (g == 0) ? self_shard : (const __nv_bfloat162*)g_ce_ar_stage[g][0];
        const __nv_bfloat162* s1 = (g == 1) ? self_shard : (const __nv_bfloat162*)g_ce_ar_stage[g][1];
        const __nv_bfloat162* s2 = (g == 2) ? self_shard : (const __nv_bfloat162*)g_ce_ar_stage[g][2];
        const __nv_bfloat162* s3 = (g == 3) ? self_shard : (const __nv_bfloat162*)g_ce_ar_stage[g][3];
        local_reduce4_bf16_kernel<<<8, 256, 0, (cudaStream_t)streams_4[g]>>>(self_shard, s0, s1, s2, s3, shard_elems / 2ULL);
        cudaEventRecord(g_ce_ev[g][0], (cudaStream_t)streams_4[g]);
    }

    // Step 3: 3 staggered 1-peer-per-step CE broadcast hops (each GPU g sends reduced shard g to peers)
    for (int hop = 1; hop <= 3; ++hop) {
        for (int g = 0; g < NGPU; ++g) {
            int dst_gpu = (g + hop) % NGPU;
            cudaSetDevice(g);
            const char* src_ptr = (const char*)ptrs_4[g] + (size_t)g * shard_bytes;
            char* dst_ptr = (char*)ptrs_4[dst_gpu] + (size_t)g * shard_bytes;
            size_t sub = shard_bytes / (size_t)pace_chunks;
            for (int c = 0; c < pace_chunks; ++c) {
                cudaMemcpyAsync(dst_ptr + c * sub, src_ptr + c * sub, sub, cudaMemcpyDeviceToDevice, (cudaStream_t)streams_4[g]);
            }
            cudaEventRecord(g_ce_ev[g][hop], (cudaStream_t)streams_4[g]);
        }
        for (int g = 0; g < NGPU; ++g) {
            int src_gpu = (g + NGPU - hop) % NGPU;
            cudaSetDevice(g);
            cudaStreamWaitEvent((cudaStream_t)streams_4[g], g_ce_ev[src_gpu][hop], 0);
        }
    }
    return 0;
}

// 5c. 16-SM P2P AllReduce (designed to run inside Static-GreenContext 16-SM comm streams!)
int p5_smp2p_allreduce_bf16(uint64_t* src_ptrs_4, uint64_t* dst_ptrs_4, size_t num_bf16, uint64_t* streams_4, int n_blocks) {
    FourPtrs fp{};
    for (int g = 0; g < NGPU; ++g) {
        fp.src[g] = (const __nv_bfloat162*)src_ptrs_4[g];
        fp.dst[g] = (__nv_bfloat162*)dst_ptrs_4[g];
    }
    uint32_t step = g_smp2p_step.fetch_add(1) + 1;
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        sm_p2p_allreduce_bf16_kernel<<<n_blocks, 512, 0, (cudaStream_t)streams_4[g]>>>(fp, num_bf16 / 2ULL, g, step, g_smp2p_bars);
    }
    return 0;
}

// 5d. L2 Persistence Pinning helpers (cudaAccessPolicyWindow)
int p5_set_persisting_l2_size(int dev, size_t bytes) {
    CHECK_C(cudaSetDevice(dev));
    CHECK_C(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes));
    return 0;
}

int p5_set_stream_l2_policy(int dev, uint64_t stream_ptr, uint64_t base_ptr, size_t num_bytes, float hit_ratio, int hit_prop, int miss_prop) {
    CHECK_C(cudaSetDevice(dev));
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = (void*)base_ptr;
    attr.accessPolicyWindow.num_bytes = num_bytes;
    attr.accessPolicyWindow.hitRatio = hit_ratio;
    attr.accessPolicyWindow.hitProp = (cudaAccessProperty)hit_prop;
    attr.accessPolicyWindow.missProp = (cudaAccessProperty)miss_prop;
    CHECK_C(cudaStreamSetAttribute((cudaStream_t)stream_ptr, cudaStreamAttributeAccessPolicyWindow, &attr));
    return 0;
}

int p5_reset_stream_l2_policy(int dev, uint64_t stream_ptr) {
    CHECK_C(cudaSetDevice(dev));
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    CHECK_C(cudaStreamSetAttribute((cudaStream_t)stream_ptr, cudaStreamAttributeAccessPolicyWindow, &attr));
    return 0;
}

// 5e. Create disjoint CUDA 13.2 Green Context stream pair (e.g., 136+16 SMs) for Python ExternalStream
int p5_create_green_ctx_streams(int dev_id, int s_comp, int s_comm, uint64_t* out_st_comp, uint64_t* out_st_comm) {
    CHECK_C(cudaSetDevice(dev_id));
    CUdevice dev;
    CHECK_CU_RET(cuDeviceGet(&dev, dev_id));
    CUdevResource smRes{};
    CHECK_CU_RET(cuDeviceGetDevResource(dev, &smRes, CU_DEV_RESOURCE_TYPE_SM));
    CUdevResource r_comm{}, r_comp{};
    unsigned int nb = 1;
    CHECK_CU_RET(cuDevSmResourceSplitByCount(&r_comm, &nb, &smRes, &r_comp, 0, (unsigned int)s_comm));

    CUdevResourceDesc d_comp = nullptr, d_comm = nullptr;
    CUgreenCtx gc_comp = nullptr, gc_comm = nullptr;
    CUstream st_comp = nullptr, st_comm = nullptr;
    CHECK_CU_RET(cuDevResourceGenerateDesc(&d_comp, &r_comp, 1));
    CHECK_CU_RET(cuGreenCtxCreate(&gc_comp, d_comp, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CHECK_CU_RET(cuGreenCtxStreamCreate(&st_comp, gc_comp, CU_STREAM_NON_BLOCKING, 0));

    CHECK_CU_RET(cuDevResourceGenerateDesc(&d_comm, &r_comm, 1));
    CHECK_CU_RET(cuGreenCtxCreate(&gc_comm, d_comm, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CHECK_CU_RET(cuGreenCtxStreamCreate(&st_comm, gc_comm, CU_STREAM_NON_BLOCKING, 0));

    *out_st_comp = (uint64_t)st_comp;
    *out_st_comm = (uint64_t)st_comm;
    return 0;
}

void ce_destroy() {
    ce_stop(0);
    cpu_burn_stop();
    if (!g_inited) return;
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        if (g_gexec_pair[g]) cudaGraphExecDestroy(g_gexec_pair[g]);
        if (g_graph_pair[g]) cudaGraphDestroy(g_graph_pair[g]);
        for (int p = 0; p < NGPU; ++p) if (p != g) {
            if (g_src[g][p]) cudaFree(g_src[g][p]);
            if (g_dst[g][p]) cudaFree(g_dst[g][p]);
            if (g_st[g][p]) cudaStreamDestroy(g_st[g][p]);
        }
        for (int s = 0; s < 4; ++s) {
            if (g_ce_ar_stage[g][s]) cudaFree(g_ce_ar_stage[g][s]);
            if (g_ce_ev[g][s]) cudaEventDestroy(g_ce_ev[g][s]);
        }
        if (g_ce_ar_st[g]) cudaStreamDestroy(g_ce_ar_st[g]);
        if (g_nvls_st[g]) cudaStreamDestroy(g_nvls_st[g]);
        if (g_nvls_bars.enter_flags[g]) cudaFree(g_nvls_bars.enter_flags[g]);
        if (g_nvls_bars.exit_flags[g]) cudaFree(g_nvls_bars.exit_flags[g]);
        if (g_smp2p_bars.enter_flags[g]) cudaFree(g_smp2p_bars.enter_flags[g]);
        if (g_smp2p_bars.exit_flags[g]) cudaFree(g_smp2p_bars.exit_flags[g]);
        if (g_mc_va[g]) { cuMemUnmap(g_mc_va[g], g_mc_size); cuMemAddressFree(g_mc_va[g], g_mc_size); }
        if (g_uc_va[g]) { cuMemUnmap(g_uc_va[g], g_mc_size); cuMemAddressFree(g_uc_va[g], g_mc_size); }
        if (g_phys_handles[g]) cuMemRelease(g_phys_handles[g]);
    }
    if (g_mc_handle) cuMemRelease(g_mc_handle);
    g_nvls_ready = false;
    g_inited = false;
}

} // extern "C"
