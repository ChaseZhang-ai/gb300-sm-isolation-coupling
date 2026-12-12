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
    if (err_ != cudaSuccess) { fprintf(stderr, "[libce_nvls_r3] CUDA err %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(err_), (int)err_); return -1; } \
} while(0)

#define CHECK_CU_RET(call) do { \
    CUresult err_ = (call); \
    if (err_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorString(err_, &s_); fprintf(stderr, "[libce_nvls_r3] CU err %s:%d: %s (%d)\n", __FILE__, __LINE__, s_ ? s_ : "unknown", (int)err_); return -1; } \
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
// 2. CUDA-Graph-Safe GPU-Side Monotonic 4-GPU Barrier & NVLS Multicast
//    Uses device-resident per-block monotonic step counters so the EXACT
//    same captured CUDA Graph can replay arbitrarily many times with ZERO
//    host parameter updates and ZERO cross-device CUDA events!
// =========================================================================
struct GraphBarPtrs {
    uint32_t* enter_flags[4]; // [MAX_BAR_BLOCKS * 4]
    uint32_t* exit_flags[4];  // [MAX_BAR_BLOCKS * 4]
    uint32_t* block_step[4];  // [MAX_BAR_BLOCKS]
};

__device__ __forceinline__ uint32_t next_block_step(GraphBarPtrs& bars, int gpu_id, int b) {
    uint32_t s = bars.block_step[gpu_id][b] + 1U;
    bars.block_step[gpu_id][b] = s;
    return s;
}

__device__ __forceinline__ void gpu_bar_sync_phase(uint32_t* flags_4[4], int gpu_id, int b, uint32_t step_val) {
    __threadfence_system();
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t* rf = &flags_4[p][b * 4 + gpu_id];
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(rf), "r"(step_val) : "memory");
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t* lf = &flags_4[gpu_id][b * 4 + p];
        uint32_t v = 0;
        do {
            asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(lf) : "memory");
        } while (v < step_val);
    }
}

// Lightweight 1-thread 4-GPU system-memory barrier for CUDA-Graph-captured Zero-SM CE AllReduce
__global__ void ce_gpu_barrier_kernel(int gpu_id, GraphBarPtrs bars) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint32_t step_val = next_block_step(bars, gpu_id, 0);
        gpu_bar_sync_phase(bars.enter_flags, gpu_id, 0, step_val);
    }
}

// Optional GPU-side microsecond pacing delay for PACE-CE inside CUDA Graphs
__global__ void ce_pace_delay_kernel(uint32_t delay_ns) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint32_t rem = delay_ns;
        while (rem > 0) {
            uint32_t chunk = (rem > 100000U) ? 100000U : rem;
            __nanosleep(chunk);
            rem -= chunk;
        }
    }
}

// Genuine Blackwell/Hopper NVLS Hardware Multicast AllReduce (BF16) — CUDA-Graph-safe!
__global__ void nvls_allreduce_bf16_graph_kernel(
    uint4* __restrict__ mc_ptr,
    size_t n_vec4,
    int gpu_id,
    GraphBarPtrs bars)
{
    const int b = blockIdx.x;
    __shared__ uint32_t s_step;
    if (threadIdx.x == 0) {
        uint32_t step_val = next_block_step(bars, gpu_id, b);
        s_step = step_val;
        gpu_bar_sync_phase(bars.enter_flags, gpu_id, b, step_val);
    }
    __syncthreads();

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
    if (threadIdx.x == 0) {
        gpu_bar_sync_phase(bars.exit_flags, gpu_id, b, s_step);
    }
}

// Direct 4-GPU SM-P2P AllReduce (BF16) for Static-GreenContext (16 SMs) — CUDA-Graph-safe!
struct FourPtrs {
    const __nv_bfloat162* src[4];
    __nv_bfloat162* dst[4];
};

__global__ void sm_p2p_allreduce_bf16_graph_kernel(
    FourPtrs ptrs,
    size_t n_bf16x2,
    int gpu_id,
    GraphBarPtrs bars)
{
    const int b = blockIdx.x;
    __shared__ uint32_t s_step;
    if (threadIdx.x == 0) {
        uint32_t step_val = next_block_step(bars, gpu_id, b);
        s_step = step_val;
        gpu_bar_sync_phase(bars.enter_flags, gpu_id, b, step_val);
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
        gpu_bar_sync_phase(bars.exit_flags, gpu_id, b, s_step);
    }
}

// Local 4-way BF16 reduce-sum on 1/4 shard (used with Zero-SM CE Ring AllReduce)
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

// NVLS Multicast state (128 MiB buffer aligned to MC granularity for zero-copy 4-slot o0/o1/d0/d1)
bool g_nvls_ready = false;
CUmemGenericAllocationHandle g_mc_handle = 0;
CUmemGenericAllocationHandle g_phys_handles[NGPU] = {};
CUdeviceptr g_mc_va[NGPU] = {};
CUdeviceptr g_uc_va[NGPU] = {};
size_t g_mc_size = 0;
GraphBarPtrs g_nvls_bars{};
GraphBarPtrs g_smp2p_bars{};
GraphBarPtrs g_ce_bars{};
cudaStream_t g_nvls_st[NGPU] = {};

// CE Ring AllReduce staging buffers (16 MiB x 4 = 64 MiB per GPU)
void* g_ce_ar_stage[NGPU][4] = {};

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

// Pillar 2C / R3-A Socket-0 CPU Burn state
std::atomic<bool> g_cpu_burn_stop{false};
std::vector<std::thread> g_cpu_burn_threads;
volatile double g_cpu_burn_sink = 0.0;

int alloc_graph_bars(GraphBarPtrs& b) {
    for (int g = 0; g < NGPU; ++g) {
        CHECK_C(cudaSetDevice(g));
        CHECK_C(cudaMalloc(&b.enter_flags[g], MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));
        CHECK_C(cudaMalloc(&b.exit_flags[g],  MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));
        CHECK_C(cudaMalloc(&b.block_step[g],  MAX_BAR_BLOCKS * sizeof(uint32_t)));
        CHECK_C(cudaMemset(b.enter_flags[g], 0, MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));
        CHECK_C(cudaMemset(b.exit_flags[g],  0, MAX_BAR_BLOCKS * 4 * sizeof(uint32_t)));
        CHECK_C(cudaMemset(b.block_step[g],  0, MAX_BAR_BLOCKS * sizeof(uint32_t)));
    }
    return 0;
}

void free_graph_bars(GraphBarPtrs& b) {
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        if (b.enter_flags[g]) { cudaFree(b.enter_flags[g]); b.enter_flags[g] = nullptr; }
        if (b.exit_flags[g])  { cudaFree(b.exit_flags[g]);  b.exit_flags[g] = nullptr; }
        if (b.block_step[g])  { cudaFree(b.block_step[g]);  b.block_step[g] = nullptr; }
    }
}

int init_nvls_internal() {
    if (g_nvls_ready) return 0;
    CHECK_CU_RET(cuInit(0));
    CUmulticastObjectProp mcProp{};
    mcProp.numDevices = NGPU;
    size_t gran = 0;
    CHECK_CU_RET(cuMulticastGetGranularity(&gran, &mcProp, CU_MULTICAST_GRANULARITY_RECOMMENDED));
    if (gran == 0) gran = 2ULL * 1024 * 1024;
    size_t want = 128ULL * 1024 * 1024; // 128 MiB -> fits 4x 32 MiB zero-copy slots!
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
        CUmemAllocationProp allocProp{};
        allocProp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        allocProp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        allocProp.location.id = g;
        allocProp.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;

        CUresult cr = cuMemCreate(&g_phys_handles[g], g_mc_size, &allocProp, 0);
        if (cr != CUDA_SUCCESS) {
            allocProp.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
            CHECK_CU_RET(cuMemCreate(&g_phys_handles[g], g_mc_size, &allocProp, 0));
        }
        CHECK_CU_RET(cuMulticastBindMem(g_mc_handle, 0, g_phys_handles[g], 0, g_mc_size, 0));

        CHECK_CU_RET(cuMemAddressReserve(&g_uc_va[g], g_mc_size, gran, 0, 0));
        CHECK_CU_RET(cuMemMap(g_uc_va[g], g_mc_size, 0, g_phys_handles[g], 0));
        CUmemAccessDesc ucAcc{};
        ucAcc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        ucAcc.location.id = g;
        ucAcc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CHECK_CU_RET(cuMemSetAccess(g_uc_va[g], g_mc_size, &ucAcc, 1));

        CHECK_CU_RET(cuMemAddressReserve(&g_mc_va[g], g_mc_size, gran, 0, 0));
        CHECK_CU_RET(cuMemMap(g_mc_va[g], g_mc_size, 0, g_mc_handle, 0));
        CUmemAccessDesc mcAcc{};
        mcAcc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        mcAcc.location.id = g;
        mcAcc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CHECK_CU_RET(cuMemSetAccess(g_mc_va[g], g_mc_size, &mcAcc, 1));

        CHECK_C(cudaStreamCreateWithFlags(&g_nvls_st[g], cudaStreamNonBlocking));
    }
    if (alloc_graph_bars(g_nvls_bars) != 0) return -1;
    if (alloc_graph_bars(g_smp2p_bars) != 0) return -1;
    if (alloc_graph_bars(g_ce_bars) != 0) return -1;
    g_nvls_ready = true;
    return 0;
}

} // namespace

extern "C" {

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
        for (int s = 0; s < 4; ++s) {
            CHECK_C(cudaMalloc(&g_ce_ar_stage[g][s], 16ULL * 1024 * 1024));
        }
    }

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
        fprintf(stderr, "[libce_nvls_r3] WARNING: NVLS init returned %d\n", nvls_rc);
    }
    g_inited = true;
    return 0;
}

int nvls_is_ready() { return g_nvls_ready ? 1 : 0; }
size_t nvls_buffer_bytes() { return g_mc_size; }
uint64_t nvls_get_unicast_ptr(int g) { return (g >= 0 && g < NGPU) ? (uint64_t)g_uc_va[g] : 0ULL; }

void ce_set_pace_sleep_us(int us) { g_pace_sleep_us = us; }
void ce_set_nvls_blocks(int nb) { if (nb >= 1 && nb <= MAX_BAR_BLOCKS) g_nvls_blocks = nb; }

int ce_start(int mode, int pre_ms) {
    if (!g_inited) { if (ce_init() != 0) return -1; }
    g_active_mode = mode;
    if (mode == 0) return 0;
    g_stop.store(false);
    g_in_win.store(false);
    for (int g = 0; g < NGPU; ++g) { g_tx_bytes[g].store(0); g_rx_bytes[g].store(0); }
    g_workers.clear();
    const size_t nv4 = CHUNK_BYTES / sizeof(uint4);

    for (int g = 0; g < NGPU; ++g) {
        if (mode == 4 && (g == 1 || g == 3)) continue;
        if (mode == 5 && (g == 0 || g == 2)) continue;
        const int sleep_us = g_pace_sleep_us;
        g_workers.emplace_back([g, mode, nv4, sleep_us]() {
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
// 5. CUDA-Graph-Capturable 4-GPU AllReduce Primitives for R3-C
//    Every primitive has ZERO cross-device CUDA events and uses device-side
//    monotonic barriers -> 100% capturable into 4 per-GPU CUDA Graphs!
// =========================================================================

// 5a. NVLS Multicast AllReduce (BF16) — CUDA-Graph-capturable!
//     Supports automatic zero-copy if ptrs_4[g] is inside g_uc_va[g],
//     or clean D2D copy into slot_idx * 32 MiB inside g_uc_va[g].
int p5_nvls_allreduce_bf16_graph(uint64_t* ptrs_4, size_t num_bf16, uint64_t* streams_4, int n_blocks, int slot_idx) {
    if (!g_nvls_ready) return -1;
    size_t bytes = num_bf16 * 2ULL;
    size_t slot_off = (size_t)(slot_idx & 3) * (32ULL * 1024 * 1024);
    if (slot_off + bytes > g_mc_size) {
        slot_off = 0;
        if (bytes > g_mc_size) return -2;
    }
    size_t n_vec4 = (bytes + 15ULL) / 16ULL;
    bool inplace = (ptrs_4[0] >= (uint64_t)g_uc_va[0]) && (ptrs_4[0] + bytes <= (uint64_t)g_uc_va[0] + g_mc_size);
    size_t mc_off = inplace ? (size_t)(ptrs_4[0] - (uint64_t)g_uc_va[0]) : slot_off;

    if (!inplace) {
        for (int g = 0; g < NGPU; ++g) {
            cudaSetDevice(g);
            cudaMemcpyAsync((void*)((char*)g_uc_va[g] + mc_off), (const void*)ptrs_4[g], bytes,
                            cudaMemcpyDeviceToDevice, (cudaStream_t)streams_4[g]);
        }
    }
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        nvls_allreduce_bf16_graph_kernel<<<n_blocks, 512, 0, (cudaStream_t)streams_4[g]>>>(
            (uint4*)((char*)g_mc_va[g] + mc_off), n_vec4, g, g_nvls_bars);
    }
    if (!inplace) {
        for (int g = 0; g < NGPU; ++g) {
            cudaSetDevice(g);
            cudaMemcpyAsync((void*)ptrs_4[g], (const void*)((char*)g_uc_va[g] + mc_off), bytes,
                            cudaMemcpyDeviceToDevice, (cudaStream_t)streams_4[g]);
        }
    }
    return 0;
}

// 5b. Zero-SM Copy-Engine Staggered Ring AllReduce (BF16) — 100% CUDA-Graph-capturable!
//     Uses 1-thread GPU system-memory barriers between hops (ZERO cross-GPU CUDA events!).
//     When pace_chunks > 1 and pace_delay_ns > 0, inserts GPU-side nanosleep pacing for PACE-CE.
int p5_ce_allreduce_bf16_graph(uint64_t* ptrs_4, size_t num_bf16, uint64_t* streams_4, int pace_chunks, int pace_delay_ns) {
    size_t shard_elems = num_bf16 / 4ULL;
    size_t shard_bytes = shard_elems * 2ULL;
    if (shard_bytes > 16ULL * 1024 * 1024) return -2;
    if (pace_chunks < 1) pace_chunks = 1;

    // Entry 4-GPU barrier: ensure all 4 GPUs finished producing input before peer reads
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        ce_gpu_barrier_kernel<<<1, 1, 0, (cudaStream_t)streams_4[g]>>>(g, g_ce_bars);
    }

    // Step 1: 3 staggered 1-peer-per-hop CE gather hops (each GPU g pushes shard dst_g to dst_g)
    // All 3 hops target distinct staging buffers on distinct peers -> only 1 post-gather barrier needed!
    for (int hop = 1; hop <= 3; ++hop) {
        for (int g = 0; g < NGPU; ++g) {
            int dst_gpu = (g + hop) % NGPU;
            cudaSetDevice(g);
            const char* src_ptr = (const char*)ptrs_4[g] + (size_t)dst_gpu * shard_bytes;
            char* dst_ptr = (char*)g_ce_ar_stage[dst_gpu][g];
            size_t sub = shard_bytes / (size_t)pace_chunks;
            for (int c = 0; c < pace_chunks; ++c) {
                cudaMemcpyAsync(dst_ptr + c * sub, src_ptr + c * sub, sub,
                                cudaMemcpyDeviceToDevice, (cudaStream_t)streams_4[g]);
                if (pace_delay_ns > 0 && c + 1 < pace_chunks) {
                    ce_pace_delay_kernel<<<1, 1, 0, (cudaStream_t)streams_4[g]>>>((uint32_t)pace_delay_ns);
                }
            }
        }
    }
    // Post-gather 4-GPU barrier: all staging buffers populated and all peers done reading ptrs_4!
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        ce_gpu_barrier_kernel<<<1, 1, 0, (cudaStream_t)streams_4[g]>>>(g, g_ce_bars);
    }

    // Step 2: Local 4-way reduce on each GPU's own 1/4 shard (8 blocks)
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        __nv_bfloat162* self_shard = (__nv_bfloat162*)((char*)ptrs_4[g] + (size_t)g * shard_bytes);
        const __nv_bfloat162* s0 = (g == 0) ? self_shard : (const __nv_bfloat162*)g_ce_ar_stage[g][0];
        const __nv_bfloat162* s1 = (g == 1) ? self_shard : (const __nv_bfloat162*)g_ce_ar_stage[g][1];
        const __nv_bfloat162* s2 = (g == 2) ? self_shard : (const __nv_bfloat162*)g_ce_ar_stage[g][2];
        const __nv_bfloat162* s3 = (g == 3) ? self_shard : (const __nv_bfloat162*)g_ce_ar_stage[g][3];
        local_reduce4_bf16_kernel<<<8, 256, 0, (cudaStream_t)streams_4[g]>>>(self_shard, s0, s1, s2, s3, shard_elems / 2ULL);
    }

    // Step 3: 3 staggered 1-peer-per-hop CE broadcast hops (each GPU g pushes its reduced shard g to peers)
    for (int hop = 1; hop <= 3; ++hop) {
        for (int g = 0; g < NGPU; ++g) {
            int dst_gpu = (g + hop) % NGPU;
            cudaSetDevice(g);
            const char* src_ptr = (const char*)ptrs_4[g] + (size_t)g * shard_bytes;
            char* dst_ptr = (char*)ptrs_4[dst_gpu] + (size_t)g * shard_bytes;
            size_t sub = shard_bytes / (size_t)pace_chunks;
            for (int c = 0; c < pace_chunks; ++c) {
                cudaMemcpyAsync(dst_ptr + c * sub, src_ptr + c * sub, sub,
                                cudaMemcpyDeviceToDevice, (cudaStream_t)streams_4[g]);
                if (pace_delay_ns > 0 && c + 1 < pace_chunks) {
                    ce_pace_delay_kernel<<<1, 1, 0, (cudaStream_t)streams_4[g]>>>((uint32_t)pace_delay_ns);
                }
            }
        }
    }
    // Exit 4-GPU barrier: all peers have received all 4 reduced shards
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        ce_gpu_barrier_kernel<<<1, 1, 0, (cudaStream_t)streams_4[g]>>>(g, g_ce_bars);
    }
    return 0;
}

// 5c. 16-SM P2P AllReduce (BF16) for Static-GreenContext — 100% CUDA-Graph-capturable!
int p5_smp2p_allreduce_bf16_graph(uint64_t* src_ptrs_4, uint64_t* dst_ptrs_4, size_t num_bf16, uint64_t* streams_4, int n_blocks) {
    FourPtrs fp{};
    for (int g = 0; g < NGPU; ++g) {
        fp.src[g] = (const __nv_bfloat162*)src_ptrs_4[g];
        fp.dst[g] = (__nv_bfloat162*)dst_ptrs_4[g];
    }
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        sm_p2p_allreduce_bf16_graph_kernel<<<n_blocks, 512, 0, (cudaStream_t)streams_4[g]>>>(
            fp, num_bf16 / 2ULL, g, g_smp2p_bars);
    }
    return 0;
}

// 5d. L2 Persistence Pinning helpers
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

// 5e. Disjoint CUDA 13.2 Green Context stream pair (136+16 SMs)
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
        }
        if (g_nvls_st[g]) cudaStreamDestroy(g_nvls_st[g]);
        if (g_mc_va[g]) { cuMemUnmap(g_mc_va[g], g_mc_size); cuMemAddressFree(g_mc_va[g], g_mc_size); }
        if (g_uc_va[g]) { cuMemUnmap(g_uc_va[g], g_mc_size); cuMemAddressFree(g_uc_va[g], g_mc_size); }
        if (g_phys_handles[g]) cuMemRelease(g_phys_handles[g]);
    }
    free_graph_bars(g_nvls_bars);
    free_graph_bars(g_smp2p_bars);
    free_graph_bars(g_ce_bars);
    if (g_mc_handle) cuMemRelease(g_mc_handle);
    g_nvls_ready = false;
    g_inited = false;
}

} // extern "C"
