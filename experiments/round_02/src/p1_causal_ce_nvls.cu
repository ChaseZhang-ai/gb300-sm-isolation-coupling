#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "nvml_sampler.hpp"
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
// 1. L2 Capacity-Cliff Working-Set Kernel (Cached RMW, default L2 caching)
// =========================================================================
__global__ void l2_cliff_kernel(uint4* __restrict__ buf, size_t n_vec4, int passes) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = buf[i];
            v.x += 1U;
            v.y ^= 0x1U;
            buf[i] = v;
        }
    }
}

// =========================================================================
// 2. Pillar 1C.1: 6 Synthetic Burst / R-W HBM3e Microbenchmark Kernels
// =========================================================================
// Steady RW50 (streaming __ldcg + __stcs with FMA pacing)
__global__ void synth_steady_rw50(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec4, int passes, int fma_iters) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = __ldcg(&src[i]);
            if (fma_iters > 0) {
                float a = __uint_as_float(v.x | 0x3f800000U);
                float b = __uint_as_float(v.y | 0x3f800000U);
                float c = __uint_as_float(v.z | 0x3f800000U);
                float d = __uint_as_float(v.w | 0x3f800000U);
                #pragma unroll 4
                for (int k = 0; k < fma_iters; ++k) {
                    a = fmaf(a, 0.99999f, b); b = fmaf(b, 0.99998f, c);
                    c = fmaf(c, 0.99997f, d); d = fmaf(d, 0.99996f, a);
                }
                v.x = __float_as_uint(a); v.y = __float_as_uint(b);
                v.z = __float_as_uint(c); v.w = __float_as_uint(d);
            }
            __stcs(&dst[i], v);
        }
    }
}

// Steady Read100 (100% read-only __ldcg with FMA pacing)
__global__ void synth_steady_read100(const uint4* __restrict__ src, uint64_t* __restrict__ sink, size_t n_vec4, int passes, int fma_iters) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float a = 1.0f, b = 1.01f, c = 0.99f, d = 1.02f;
    uint32_t acc = 0;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = __ldcg(&src[i]);
            acc ^= (v.x ^ v.y ^ v.z ^ v.w);
            if (fma_iters > 0) {
                a = fmaf(a, 0.99999f, __uint_as_float(v.x | 0x3f800000U) * 1e-4f);
                #pragma unroll 4
                for (int k = 0; k < fma_iters; ++k) {
                    a = fmaf(a, 0.99999f, b); b = fmaf(b, 0.99998f, c);
                    c = fmaf(c, 0.99997f, d); d = fmaf(d, 0.99996f, a);
                }
            }
        }
    }
    if ((acc == 0xdeadbeefU) && (a == -99999.0f)) sink[tid & 255] = (uint64_t)acc + (uint64_t)__float_as_uint(a + b + c + d);
}

// Bursty RW50: burst `burst_elems` per thread at full speed, then spin-wait `pause_cycles`
__global__ void synth_burst_rw50(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec4, int passes, int burst_elems, int pause_cycles) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int p = 0; p < passes; ++p) {
        int cnt = 0;
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = __ldcg(&src[i]);
            __stcs(&dst[i], v);
            if (++cnt >= burst_elems) {
                cnt = 0;
                if (pause_cycles > 0) {
                    uint64_t c0 = clock64();
                    while ((clock64() - c0) < (uint64_t)pause_cycles) {}
                }
            }
        }
    }
}

// Bursty Read100 (also used for burst50_read100, burst25_read100, and low_occ_read100)
__global__ void synth_burst_read100(const uint4* __restrict__ src, uint64_t* __restrict__ sink, size_t n_vec4, int passes, int burst_elems, int pause_cycles) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int p = 0; p < passes; ++p) {
        int cnt = 0;
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = __ldcg(&src[i]);
            acc ^= (v.x ^ v.y ^ v.z ^ v.w);
            if (burst_elems > 0 && ++cnt >= burst_elems) {
                cnt = 0;
                if (pause_cycles > 0) {
                    uint64_t c0 = clock64();
                    while ((clock64() - c0) < (uint64_t)pause_cycles) {}
                }
            }
        }
    }
    if (acc == 0xdeadbeefU) sink[tid & 255] = (uint64_t)acc;
}

// =========================================================================
// 3. Genuine NVLS Multicast Kernel (Isolated Benchmark + Verification)
// =========================================================================
struct NvlsBar { uint32_t* enter[4]; uint32_t* exit[4]; };

__global__ void p1_nvls_allreduce_bf16(uint4* __restrict__ mc_ptr, size_t n_vec4, int gpu_id, uint32_t step_val, NvlsBar bars) {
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

// =========================================================================
// 4. Directional Background Copy Engine (0=OFF, 1=BIDIR_FULL, 2=UNIDIR_A, 3=UNIDIR_B)
// =========================================================================
struct DirCeEngine {
    static constexpr int NGPU = 4;
    static constexpr size_t CHUNK = 64ULL * 1024 * 1024;
    static constexpr int GREPS = 16;
    void* src[4][4] = {};
    void* dst[4][4] = {};
    cudaStream_t st[4][4] = {};
    cudaGraph_t graph[4] = {};
    cudaGraphExec_t gexec[4] = {};
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> in_win{false};
    std::atomic<uint64_t> tx_bytes[4];
    std::atomic<uint64_t> rx_bytes[4];
    std::vector<std::thread> workers;
    int active_mode = 0;

    void init() {
        for (int g = 0; g < NGPU; ++g) {
            tx_bytes[g].store(0); rx_bytes[g].store(0);
            CHECK_CUDA(cudaSetDevice(g));
            for (int p = 0; p < NGPU; ++p) if (p != g) {
                cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CHECK_CUDA(e);
                cudaGetLastError();
                CHECK_CUDA(cudaMalloc(&src[g][p], CHUNK));
                CHECK_CUDA(cudaMemset(src[g][p], 0x20 + g, CHUNK));
                CHECK_CUDA(cudaMalloc(&dst[g][p], CHUNK));
                CHECK_CUDA(cudaMemset(dst[g][p], 0x00, CHUNK));
                CHECK_CUDA(cudaStreamCreateWithFlags(&st[g][p], cudaStreamNonBlocking));
            }
        }
        for (int g = 0; g < NGPU; ++g) {
            int peer = g ^ 1;
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaStreamBeginCapture(st[g][peer], cudaStreamCaptureModeThreadLocal));
            for (int r = 0; r < GREPS; ++r)
                CHECK_CUDA(cudaMemcpyAsync(dst[peer][g], src[g][peer], CHUNK, cudaMemcpyDeviceToDevice, st[g][peer]));
            CHECK_CUDA(cudaStreamEndCapture(st[g][peer], &graph[g]));
            CHECK_CUDA(cudaGraphInstantiate(&gexec[g], graph[g], 0));
        }
    }

    void set_streaming_policy(bool enable) {
        for (int g = 0; g < NGPU; ++g) {
            int peer = g ^ 1;
            CHECK_CUDA(cudaSetDevice(g));
            cudaStreamAttrValue attr{};
            if (enable) {
                attr.accessPolicyWindow.base_ptr = dst[peer][g];
                attr.accessPolicyWindow.num_bytes = CHUNK;
                attr.accessPolicyWindow.hitRatio = 1.0f;
                attr.accessPolicyWindow.hitProp = cudaAccessPropertyStreaming;
                attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            } else {
                attr.accessPolicyWindow.num_bytes = 0;
            }
            cudaStreamSetAttribute(st[g][peer], cudaStreamAttributeAccessPolicyWindow, &attr);
            cudaGetLastError();
        }
    }

    void start(int mode) {
        active_mode = mode;
        if (mode == 0) return;
        stop_flag.store(false);
        in_win.store(false);
        for (int g = 0; g < NGPU; ++g) { tx_bytes[g].store(0); rx_bytes[g].store(0); }
        workers.clear();
        for (int g = 0; g < NGPU; ++g) {
            if (mode == 2 && (g == 1 || g == 3)) continue; // 0->1, 2->3
            if (mode == 3 && (g == 0 || g == 2)) continue; // 1->0, 3->2
            workers.emplace_back([this, g]() {
                CHECK_CUDA(cudaSetDevice(g));
                int peer = g ^ 1;
                cudaStream_t s = st[g][peer];
                while (!stop_flag.load(std::memory_order_relaxed)) {
                    cudaGraphLaunch(gexec[g], s);
                    cudaStreamSynchronize(s);
                    if (in_win.load(std::memory_order_relaxed)) {
                        uint64_t b = (uint64_t)CHUNK * GREPS;
                        tx_bytes[g].fetch_add(b, std::memory_order_relaxed);
                        rx_bytes[peer].fetch_add(b, std::memory_order_relaxed);
                    }
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(160));
    }

    void begin_window() {
        for (int g = 0; g < NGPU; ++g) { tx_bytes[g].store(0); rx_bytes[g].store(0); }
        in_win.store(true);
    }

    void end_window(double win_s, double tx_gbs[4], double rx_gbs[4]) {
        in_win.store(false);
        for (int g = 0; g < NGPU; ++g) {
            tx_gbs[g] = (active_mode && win_s > 0) ? (double)tx_bytes[g].load() / win_s / 1e9 : 0.0;
            rx_gbs[g] = (active_mode && win_s > 0) ? (double)rx_bytes[g].load() / win_s / 1e9 : 0.0;
        }
    }

    void stop() {
        if (active_mode == 0) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(160));
        stop_flag.store(true);
        for (auto& th : workers) if (th.joinable()) th.join();
        workers.clear();
        active_mode = 0;
    }

    void destroy() {
        stop();
        for (int g = 0; g < NGPU; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            if (gexec[g]) cudaGraphExecDestroy(gexec[g]);
            if (graph[g]) cudaGraphDestroy(graph[g]);
            for (int p = 0; p < NGPU; ++p) if (p != g) {
                cudaFree(src[g][p]); cudaFree(dst[g][p]); cudaStreamDestroy(st[g][p]);
            }
        }
    }
};

struct TrialRec {
    std::string group, name, mode;
    int seed = 0;
    double ws_mb = 0.0;
    double elapsed_ms[4] = {};
    double comp_bw_gbs[4] = {};
    double tx_gbs[4] = {};
    double rx_gbs[4] = {};
    double sm_clk[4] = {};
    double power_w[4] = {};
    double temp_c[4] = {};
};

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : "artifacts";
    CHECK_CU(cuInit(0));
    constexpr int NGPU = 4;
    const std::vector<int> SEEDS = {0, 1, 2, 3, 4};

    DirCeEngine ce;
    ce.init();

    NvmlSampler nvml(NGPU, 10);
    nvml.start();

    // Allocate 512 MB compute buffers per GPU
    const size_t MAX_BUF = 512ULL * 1024 * 1024;
    uint4* d_src[4] = {};
    uint4* d_dst[4] = {};
    uint64_t* d_sink[4] = {};
    cudaStream_t comp_st[4] = {};
    cudaEvent_t ev0[4] = {}, ev1[4] = {};
    for (int g = 0; g < NGPU; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMalloc(&d_src[g], MAX_BUF));
        CHECK_CUDA(cudaMalloc(&d_dst[g], MAX_BUF));
        CHECK_CUDA(cudaMalloc(&d_sink[g], 1024));
        CHECK_CUDA(cudaMemset(d_src[g], 0x33 + g, MAX_BUF));
        CHECK_CUDA(cudaMemset(d_dst[g], 0x11 + g, MAX_BUF));
        CHECK_CUDA(cudaMemset(d_sink[g], 0, 1024));
        CHECK_CUDA(cudaStreamCreateWithFlags(&comp_st[g], cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreate(&ev0[g]));
        CHECK_CUDA(cudaEventCreate(&ev1[g]));
    }

    int sm_cnt = 152, max_persist_l2 = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, 0));
    CHECK_CUDA(cudaDeviceGetAttribute(&max_persist_l2, cudaDevAttrMaxPersistingL2CacheSize, 0));
    printf("Pillar 1 native binary: sm_count=%d, max_persisting_l2=%d bytes (%.2f MB)\n",
           sm_cnt, max_persist_l2, max_persist_l2 / (1024.0 * 1024.0));

    const int blocks_full = sm_cnt * 4;
    const int threads_full = 256;

    // 3s thermal pre-warm across all 4 GPUs
    printf("Running 2.5s GPU thermal pre-warm...\n");
    for (int g = 0; g < NGPU; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        synth_steady_rw50<<<blocks_full, threads_full, 0, comp_st[g]>>>(d_src[g], d_dst[g], MAX_BUF / 16, 16, 0);
    }
    for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comp_st[g])); }

    // =========================================================================
    // PART 1B: 12-Point L2 Capacity-Cliff Sweep (64..512 MB) x 4 CE modes x 5 seeds
    // =========================================================================
    std::vector<int> l2_ws_mb = {64, 96, 112, 120, 128, 136, 144, 160, 192, 224, 256, 512};
    std::map<int, int> l2_passes;
    std::map<int, double> l2_iso_bw;
    printf("Calibrating 12 L2 cliff working sets for ~0.28s window...\n");
    for (int W : l2_ws_mb) {
        size_t bytes = (size_t)W * 1024ULL * 1024ULL;
        size_t nv4 = bytes / 16ULL;
        CHECK_CUDA(cudaSetDevice(0));
        // 3-pass pre-warm
        l2_cliff_kernel<<<blocks_full, threads_full, 0, comp_st[0]>>>(d_dst[0], nv4, 3);
        CHECK_CUDA(cudaStreamSynchronize(comp_st[0]));
        int probe_p = std::max(4, (int)(2048 / W));
        CHECK_CUDA(cudaEventRecord(ev0[0], comp_st[0]));
        l2_cliff_kernel<<<blocks_full, threads_full, 0, comp_st[0]>>>(d_dst[0], nv4, probe_p);
        CHECK_CUDA(cudaEventRecord(ev1[0], comp_st[0]));
        CHECK_CUDA(cudaEventSynchronize(ev1[0]));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[0], ev1[0]));
        int target_p = std::max(4, (int)llround((double)probe_p * 280.0 / std::max((double)ms, 0.5)));
        l2_passes[W] = target_p;
        double bw = 2.0 * (double)bytes * probe_p / (ms * 1e-3) / 1e9;
        l2_iso_bw[W] = bw;
        printf("  L2 W=%3d MB: iso_bw=%8.1f GB/s, passes=%d\n", W, bw, target_p);
    }

    auto run_l2_trial = [&](int W, int ce_mode, const std::string& mode_name, int seed, bool pinned, size_t pin_bytes) -> TrialRec {
        TrialRec tr;
        tr.group = pinned ? "p5a_l2_pin" : "p1b_l2_cliff";
        tr.name = "L2_" + std::to_string(W) + "MB" + (pinned ? "_PINNED" : "");
        tr.mode = mode_name;
        tr.seed = seed;
        tr.ws_mb = (double)W;
        size_t bytes = (size_t)W * 1024ULL * 1024ULL;
        size_t nv4 = bytes / 16ULL;
        int passes = l2_passes[W];

        if (pinned) {
            for (int g = 0; g < NGPU; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes));
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow.base_ptr = d_dst[g];
                attr.accessPolicyWindow.num_bytes = pin_bytes;
                attr.accessPolicyWindow.hitRatio = 1.0f;
                attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
                CHECK_CUDA(cudaStreamSetAttribute(comp_st[g], cudaStreamAttributeAccessPolicyWindow, &attr));
            }
            ce.set_streaming_policy(true);
        }

        // 3-pass pre-warm on all 4 GPUs before CE starts
        for (int g = 0; g < NGPU; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            l2_cliff_kernel<<<blocks_full, threads_full, 0, comp_st[g]>>>(d_dst[g], nv4, 3);
        }
        for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comp_st[g])); }

        ce.start(ce_mode);
        double t0_nvml = nvml.now_ms();
        auto wt0 = std::chrono::steady_clock::now();
        ce.begin_window();
        for (int g = 0; g < NGPU; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaEventRecord(ev0[g], comp_st[g]));
            l2_cliff_kernel<<<blocks_full, threads_full, 0, comp_st[g]>>>(d_dst[g], nv4, passes);
            CHECK_CUDA(cudaEventRecord(ev1[g], comp_st[g]));
        }
        for (int g = 0; g < NGPU; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaEventSynchronize(ev1[g]));
        }
        double win_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wt0).count();
        ce.end_window(win_s, tr.tx_gbs, tr.rx_gbs);
        double t1_nvml = nvml.now_ms();
        ce.stop();

        if (pinned) {
            ce.set_streaming_policy(false);
            for (int g = 0; g < NGPU; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                cudaStreamAttrValue attr{}; attr.accessPolicyWindow.num_bytes = 0;
                cudaStreamSetAttribute(comp_st[g], cudaStreamAttributeAccessPolicyWindow, &attr);
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
                cudaCtxResetPersistingL2Cache();
            }
        }

        auto nstats = nvml.summarize_window(t0_nvml, t1_nvml);
        for (int g = 0; g < NGPU; ++g) {
            float ms = 0; CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[g], ev1[g]));
            tr.elapsed_ms[g] = ms;
            tr.comp_bw_gbs[g] = 2.0 * (double)bytes * passes / (ms * 1e-3) / 1e9;
            tr.sm_clk[g] = nstats[g].mean_sm_clock_mhz;
            tr.power_w[g] = nstats[g].mean_power_w;
            tr.temp_c[g] = nstats[g].mean_temp_c;
        }
        nvml.clear();
        return tr;
    };

    std::vector<TrialRec> l2_trials;
    struct L2Cond { int W; int mode; std::string mname; };
    std::vector<L2Cond> l2_conds;
    for (int W : l2_ws_mb) {
        l2_conds.push_back({W, 0, "CE_0pct"});
        l2_conds.push_back({W, 2, "CE_UNIDIR_A"});
        l2_conds.push_back({W, 3, "CE_UNIDIR_B"});
        l2_conds.push_back({W, 1, "CE_Bidir_full"});
    }
    for (int s : SEEDS) {
        printf("=== Pillar 1B L2 Cliff Seed %d (%zu conditions) ===\n", s, l2_conds.size());
        fflush(stdout);
        std::mt19937 rng(1000 + s);
        auto ord = l2_conds;
        std::shuffle(ord.begin(), ord.end(), rng);
        for (const auto& c : ord) {
            l2_trials.push_back(run_l2_trial(c.W, c.mode, c.mname, s, false, 0));
        }
    }

    // Pillar 5A: Standalone L2 Persistence Pinning on L2_192MB (unpinned vs pinned)
    size_t pin_bytes = std::min<size_t>((size_t)max_persist_l2, (size_t)(96ULL * 1024 * 1024));
    if (pin_bytes == 0) pin_bytes = 64ULL * 1024 * 1024;
    printf("=== Pillar 5A Standalone L2_192MB Pinning Check (pin_bytes=%.1f MB) ===\n", pin_bytes / (1024.0 * 1024.0));
    std::vector<TrialRec> l2_pin_trials;
    for (int s : SEEDS) {
        l2_pin_trials.push_back(run_l2_trial(192, 0, "CE_0pct", s, false, 0));
        l2_pin_trials.push_back(run_l2_trial(192, 1, "CE_Bidir_full", s, false, 0));
        l2_pin_trials.push_back(run_l2_trial(192, 0, "CE_0pct", s, true, pin_bytes));
        l2_pin_trials.push_back(run_l2_trial(192, 1, "CE_Bidir_full", s, true, pin_bytes));
    }

    // =========================================================================
    // PART 1C.1: 6 Synthetic Burst/R-W HBM3e Microbenchmarks (~3.4 TB/s target)
    // =========================================================================
    struct SynthSpec {
        std::string name;
        int kind; // 0=steady_rw50, 1=steady_read100, 2=burst50_rw50, 3=burst50_read100, 4=burst25_read100, 5=low_occ_read100
        int grid, block, p1, p2, passes;
        double target_bw, actual_iso_bw;
    };
    const size_t HBM_NV4 = MAX_BUF / 16ULL;
    auto bench_synth_iso = [&](const SynthSpec& sp, int passes_test) -> double {
        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaEventRecord(ev0[0], comp_st[0]));
        if (sp.kind == 0) synth_steady_rw50<<<sp.grid, sp.block, 0, comp_st[0]>>>(d_src[0], d_dst[0], HBM_NV4, passes_test, sp.p1);
        else if (sp.kind == 1) synth_steady_read100<<<sp.grid, sp.block, 0, comp_st[0]>>>(d_src[0], d_sink[0], HBM_NV4, passes_test, sp.p1);
        else if (sp.kind == 2) synth_burst_rw50<<<sp.grid, sp.block, 0, comp_st[0]>>>(d_src[0], d_dst[0], HBM_NV4, passes_test, sp.p1, sp.p2);
        else synth_burst_read100<<<sp.grid, sp.block, 0, comp_st[0]>>>(d_src[0], d_sink[0], HBM_NV4, passes_test, sp.p1, sp.p2);
        CHECK_CUDA(cudaEventRecord(ev1[0], comp_st[0]));
        CHECK_CUDA(cudaEventSynchronize(ev1[0]));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[0], ev1[0]));
        double factor = (sp.kind == 0 || sp.kind == 2) ? 2.0 : 1.0;
        return factor * (double)MAX_BUF * passes_test / (ms * 1e-3) / 1e9;
    };

    std::vector<SynthSpec> synth_specs = {
        {"steady_rw50",     0, blocks_full, 256, 70,  0,    4, 3400.0, 0.0},
        {"steady_read100",  1, blocks_full, 256, 40,  0,    6, 3400.0, 0.0},
        {"burst50_rw50",    2, blocks_full, 256, 32,  4000, 4, 3400.0, 0.0},
        {"burst50_read100", 3, blocks_full, 256, 32,  4000, 6, 3400.0, 0.0},
        {"burst25_read100", 4, blocks_full, 256, 16,  8000, 4, 1800.0, 0.0}, // 25% of ~7.2 TB/s peak read
        {"low_occ_read100", 5, sm_cnt,      128, 32,  0,    6, 3400.0, 0.0}, // 4 warps/SM latency-sensitive
    };
    printf("Calibrating 6 synthetic burst/RW microbenchmarks...\n");
    for (auto& sp : synth_specs) {
        if (sp.kind == 0 || sp.kind == 1) {
            int lo = 0, hi = 240, best_p = 40; double best_err = 1e9, best_bw = 0;
            for (int it = 0; it < 9; ++it) {
                int mid = (lo + hi) / 2;
                sp.p1 = mid;
                double bw = bench_synth_iso(sp, 3);
                if (fabs(bw - sp.target_bw) < best_err) { best_err = fabs(bw - sp.target_bw); best_p = mid; best_bw = bw; }
                if (bw > sp.target_bw) lo = mid + 1; else hi = mid - 1;
            }
            sp.p1 = best_p; sp.actual_iso_bw = best_bw;
        } else if (sp.kind == 2 || sp.kind == 3 || sp.kind == 4) {
            int lo = 0, hi = 60000, best_p = 4000; double best_err = 1e9, best_bw = 0;
            for (int it = 0; it < 12; ++it) {
                int mid = (lo + hi) / 2;
                sp.p2 = mid;
                double bw = bench_synth_iso(sp, 3);
                if (fabs(bw - sp.target_bw) < best_err) { best_err = fabs(bw - sp.target_bw); best_p = mid; best_bw = bw; }
                if (bw > sp.target_bw) lo = mid + 1; else hi = mid - 1;
            }
            sp.p2 = best_p; sp.actual_iso_bw = best_bw;
        } else {
            // low_occ_read100: tune pause_cycles if > target_bw, else keep 0 (pure low-occupancy!)
            sp.p2 = 0;
            double bw0 = bench_synth_iso(sp, 3);
            if (bw0 > sp.target_bw) {
                int lo = 0, hi = 40000, best_p = 0; double best_err = fabs(bw0 - sp.target_bw), best_bw = bw0;
                for (int it = 0; it < 12; ++it) {
                    int mid = (lo + hi) / 2;
                    sp.p2 = mid;
                    double bw = bench_synth_iso(sp, 3);
                    if (fabs(bw - sp.target_bw) < best_err) { best_err = fabs(bw - sp.target_bw); best_p = mid; best_bw = bw; }
                    if (bw > sp.target_bw) lo = mid + 1; else hi = mid - 1;
                }
                sp.p2 = best_p; sp.actual_iso_bw = best_bw;
            } else {
                sp.actual_iso_bw = bw0;
            }
        }
        // Compute passes for ~0.28s window
        double factor = (sp.kind == 0 || sp.kind == 2) ? 2.0 : 1.0;
        double ms_per_pass = (factor * (double)MAX_BUF / (sp.actual_iso_bw * 1e9)) * 1000.0;
        sp.passes = std::max(2, (int)llround(280.0 / std::max(ms_per_pass, 1.0)));
        printf("  %-16s: iso_bw=%7.1f GB/s (target=%.0f), p1=%d p2=%d, passes=%d (~%.0f ms)\n",
               sp.name.c_str(), sp.actual_iso_bw, sp.target_bw, sp.p1, sp.p2, sp.passes, sp.passes * ms_per_pass);
    }

    std::vector<TrialRec> synth_trials;
    struct SynthCond { int idx; int mode; std::string mname; };
    std::vector<SynthCond> synth_conds;
    for (int i = 0; i < (int)synth_specs.size(); ++i) {
        synth_conds.push_back({i, 0, "CE_0pct"});
        synth_conds.push_back({i, 2, "CE_UNIDIR_A"});
        synth_conds.push_back({i, 3, "CE_UNIDIR_B"});
        synth_conds.push_back({i, 1, "CE_Bidir_full"});
    }
    for (int s : SEEDS) {
        printf("=== Pillar 1C.1 Synthetic Burst/RW Seed %d (%zu conditions) ===\n", s, synth_conds.size());
        fflush(stdout);
        std::mt19937 rng(2000 + s);
        auto ord = synth_conds;
        std::shuffle(ord.begin(), ord.end(), rng);
        for (const auto& c : ord) {
            const auto& sp = synth_specs[c.idx];
            TrialRec tr;
            tr.group = "p1c_synth"; tr.name = sp.name; tr.mode = c.mname; tr.seed = s; tr.ws_mb = 512.0;
            ce.start(c.mode);
            double t0_nvml = nvml.now_ms();
            auto wt0 = std::chrono::steady_clock::now();
            ce.begin_window();
            for (int g = 0; g < NGPU; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaEventRecord(ev0[g], comp_st[g]));
                if (sp.kind == 0) synth_steady_rw50<<<sp.grid, sp.block, 0, comp_st[g]>>>(d_src[g], d_dst[g], HBM_NV4, sp.passes, sp.p1);
                else if (sp.kind == 1) synth_steady_read100<<<sp.grid, sp.block, 0, comp_st[g]>>>(d_src[g], d_sink[g], HBM_NV4, sp.passes, sp.p1);
                else if (sp.kind == 2) synth_burst_rw50<<<sp.grid, sp.block, 0, comp_st[g]>>>(d_src[g], d_dst[g], HBM_NV4, sp.passes, sp.p1, sp.p2);
                else synth_burst_read100<<<sp.grid, sp.block, 0, comp_st[g]>>>(d_src[g], d_sink[g], HBM_NV4, sp.passes, sp.p1, sp.p2);
                CHECK_CUDA(cudaEventRecord(ev1[g], comp_st[g]));
            }
            for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventSynchronize(ev1[g])); }
            double win_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wt0).count();
            ce.end_window(win_s, tr.tx_gbs, tr.rx_gbs);
            double t1_nvml = nvml.now_ms();
            ce.stop();
            auto nstats = nvml.summarize_window(t0_nvml, t1_nvml);
            double factor = (sp.kind == 0 || sp.kind == 2) ? 2.0 : 1.0;
            for (int g = 0; g < NGPU; ++g) {
                float ms = 0; CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[g], ev1[g]));
                tr.elapsed_ms[g] = ms;
                tr.comp_bw_gbs[g] = factor * (double)MAX_BUF * sp.passes / (ms * 1e-3) / 1e9;
                tr.sm_clk[g] = nstats[g].mean_sm_clock_mhz;
                tr.power_w[g] = nstats[g].mean_power_w;
                tr.temp_c[g] = nstats[g].mean_temp_c;
            }
            nvml.clear();
            synth_trials.push_back(tr);
        }
    }

    // =========================================================================
    // PART 1C.2: 3-Peer Full-Mesh CE Serialization Diagnosis (6 schedules x 5 seeds)
    // =========================================================================
    printf("=== Pillar 1C.2: 3-Peer Full-Mesh CE 6-Schedule Diagnosis ===\n");
    struct MeshRec { std::string sched; int seed; double bw_gbs; };
    std::vector<MeshRec> mesh_recs;
    const size_t MCHUNK = 64ULL * 1024 * 1024;
    const int MPASS = 16;

    // Build 6-stream fork-join CUDA Graph per GPU (3 concurrent peer memcpy branches per graph!)
    cudaGraph_t mesh_g[4] = {};
    cudaGraphExec_t mesh_ge[4] = {};
    for (int g = 0; g < NGPU; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        cudaEvent_t fork_ev, join_ev[3];
        CHECK_CUDA(cudaEventCreate(&fork_ev));
        int pi = 0;
        cudaStream_t root = comp_st[g];
        CHECK_CUDA(cudaStreamBeginCapture(root, cudaStreamCaptureModeThreadLocal));
        CHECK_CUDA(cudaEventRecord(fork_ev, root));
        for (int p = 0; p < NGPU; ++p) if (p != g) {
            CHECK_CUDA(cudaEventCreate(&join_ev[pi]));
            CHECK_CUDA(cudaStreamWaitEvent(ce.st[g][p], fork_ev, 0));
            for (int r = 0; r < 4; ++r)
                CHECK_CUDA(cudaMemcpyAsync(ce.dst[p][g], ce.src[g][p], MCHUNK, cudaMemcpyDeviceToDevice, ce.st[g][p]));
            CHECK_CUDA(cudaEventRecord(join_ev[pi], ce.st[g][p]));
            CHECK_CUDA(cudaStreamWaitEvent(root, join_ev[pi], 0));
            pi++;
        }
        CHECK_CUDA(cudaStreamEndCapture(root, &mesh_g[g]));
        CHECK_CUDA(cudaGraphInstantiate(&mesh_ge[g], mesh_g[g], 0));
        CHECK_CUDA(cudaEventDestroy(fork_ev));
        for (int k = 0; k < 3; ++k) CHECK_CUDA(cudaEventDestroy(join_ev[k]));
    }

    for (int s : SEEDS) {
        auto sync_all = [&]() { for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaDeviceSynchronize()); } };
        // 1. 1stream_fullmesh
        sync_all();
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < MPASS; ++r)
            for (int g = 0; g < NGPU; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                for (int p = 0; p < NGPU; ++p) if (p != g)
                    CHECK_CUDA(cudaMemcpyAsync(ce.dst[p][g], ce.src[g][p], MCHUNK, cudaMemcpyDeviceToDevice, comp_st[g]));
            }
        sync_all();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        mesh_recs.push_back({"1stream_fullmesh", s, 2.0 * 3.0 * MCHUNK * MPASS / dt / 1e9});

        // 2. 3stream_unidir_tx (GPU0 -> {1,2,3} on 3 streams, pure TX egress!)
        sync_all();
        t0 = std::chrono::steady_clock::now();
        CHECK_CUDA(cudaSetDevice(0));
        for (int r = 0; r < MPASS; ++r)
            for (int p = 1; p < NGPU; ++p)
                CHECK_CUDA(cudaMemcpyAsync(ce.dst[p][0], ce.src[0][p], MCHUNK, cudaMemcpyDeviceToDevice, ce.st[0][p]));
        sync_all();
        dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        mesh_recs.push_back({"3stream_unidir_tx", s, 3.0 * MCHUNK * MPASS / dt / 1e9});

        // 3. 3stream_unidir_rx ({1,2,3} -> GPU0 on 3 streams, pure RX ingress!)
        sync_all();
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < MPASS; ++r)
            for (int g = 1; g < NGPU; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaMemcpyAsync(ce.dst[0][g], ce.src[g][0], MCHUNK, cudaMemcpyDeviceToDevice, ce.st[g][0]));
            }
        sync_all();
        dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        mesh_recs.push_back({"3stream_unidir_rx", s, 3.0 * MCHUNK * MPASS / dt / 1e9});

        // 4. 3stream_bidir (all 4 GPUs x 3 non-blocking streams simultaneously)
        sync_all();
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < MPASS; ++r)
            for (int g = 0; g < NGPU; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                for (int p = 0; p < NGPU; ++p) if (p != g)
                    CHECK_CUDA(cudaMemcpyAsync(ce.dst[p][g], ce.src[g][p], MCHUNK, cudaMemcpyDeviceToDevice, ce.st[g][p]));
            }
        sync_all();
        dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        mesh_recs.push_back({"3stream_bidir", s, 2.0 * 3.0 * MCHUNK * MPASS / dt / 1e9});

        // 5. 6stream_bidir_graph (concurrent multi-branch graph per GPU launched from 4 threads)
        sync_all();
        t0 = std::chrono::steady_clock::now();
        {
            std::vector<std::thread> ths;
            for (int g = 0; g < NGPU; ++g) {
                ths.emplace_back([&, g]() {
                    CHECK_CUDA(cudaSetDevice(g));
                    for (int k = 0; k < MPASS / 4; ++k) CHECK_CUDA(cudaGraphLaunch(mesh_ge[g], comp_st[g]));
                    CHECK_CUDA(cudaStreamSynchronize(comp_st[g]));
                });
            }
            for (auto& th : ths) th.join();
        }
        dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        mesh_recs.push_back({"6stream_bidir_graph", s, 2.0 * 3.0 * MCHUNK * MPASS / dt / 1e9});

        // 6a. paired_ref (0<->1, 2<->3)
        sync_all();
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < MPASS * 2; ++r)
            for (int g = 0; g < NGPU; ++g) {
                int p = g ^ 1; CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaMemcpyAsync(ce.dst[p][g], ce.src[g][p], MCHUNK, cudaMemcpyDeviceToDevice, ce.st[g][p]));
            }
        sync_all();
        dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        mesh_recs.push_back({"paired_ref", s, 2.0 * MCHUNK * (MPASS * 2) / dt / 1e9});

        // 6b. ring_ref (g -> (g+1)%4)
        sync_all();
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < MPASS * 2; ++r)
            for (int g = 0; g < NGPU; ++g) {
                int p = (g + 1) % NGPU; CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaMemcpyAsync(ce.dst[p][g], ce.src[g][p], MCHUNK, cudaMemcpyDeviceToDevice, ce.st[g][p]));
            }
        sync_all();
        dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        mesh_recs.push_back({"ring_ref", s, 2.0 * MCHUNK * (MPASS * 2) / dt / 1e9});
    }
    for (int g = 0; g < NGPU; ++g) { cudaGraphExecDestroy(mesh_ge[g]); cudaGraphDestroy(mesh_g[g]); }

    // =========================================================================
    // PART 1C.3: Isolated NVLS Multicast Verification + Bandwidth Benchmark
    // =========================================================================
    printf("=== Pillar 1C.3: Isolated NVLS Multicast Verification & Bandwidth ===\n");
    bool nvls_ok = false;
    double nvls_max_err = -1.0;
    struct NvlsRec { int blocks; int seed; double algbw_gbs; double busbw_gbs; double bidir_equiv_gbs; };
    std::vector<NvlsRec> nvls_recs;
    {
        CUmulticastObjectProp mcProp{}; mcProp.numDevices = NGPU;
        size_t gran = 0;
        if (cuMulticastGetGranularity(&gran, &mcProp, CU_MULTICAST_GRANULARITY_RECOMMENDED) == CUDA_SUCCESS && gran > 0) {
            size_t mc_sz = ((64ULL * 1024 * 1024 + gran - 1) / gran) * gran;
            mcProp.size = mc_sz;
            CUmemGenericAllocationHandle mcH = 0, pH[4] = {};
            CUdeviceptr mcVA[4] = {}, ucVA[4] = {};
            if (cuMulticastCreate(&mcH, &mcProp) == CUDA_SUCCESS) {
                bool ok = true;
                for (int g = 0; g < NGPU; ++g) { CUdevice d; cuDeviceGet(&d, g); if (cuMulticastAddDevice(mcH, d) != CUDA_SUCCESS) ok = false; }
                NvlsBar bars{};
                for (int g = 0; g < NGPU && ok; ++g) {
                    CHECK_CUDA(cudaSetDevice(g));
                    CUmemAllocationProp ap{}; ap.type = CU_MEM_ALLOCATION_TYPE_PINNED; ap.location.type = CU_MEM_LOCATION_TYPE_DEVICE; ap.location.id = g;
                    ap.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
                    if (cuMemCreate(&pH[g], mc_sz, &ap, 0) != CUDA_SUCCESS) {
                        ap.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
                        if (cuMemCreate(&pH[g], mc_sz, &ap, 0) != CUDA_SUCCESS) { ok = false; break; }
                    }
                    if (cuMulticastBindMem(mcH, 0, pH[g], 0, mc_sz, 0) != CUDA_SUCCESS) { ok = false; break; }
                    CUmemAccessDesc acc{}; acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE; acc.location.id = g; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    CHECK_CU(cuMemAddressReserve(&ucVA[g], mc_sz, gran, 0, 0));
                    CHECK_CU(cuMemMap(ucVA[g], mc_sz, 0, pH[g], 0));
                    CHECK_CU(cuMemSetAccess(ucVA[g], mc_sz, &acc, 1));
                    CHECK_CU(cuMemAddressReserve(&mcVA[g], mc_sz, gran, 0, 0));
                    CHECK_CU(cuMemMap(mcVA[g], mc_sz, 0, mcH, 0));
                    CHECK_CU(cuMemSetAccess(mcVA[g], mc_sz, &acc, 1));
                    CHECK_CUDA(cudaMalloc(&bars.enter[g], 64 * 4 * sizeof(uint32_t)));
                    CHECK_CUDA(cudaMalloc(&bars.exit[g],  64 * 4 * sizeof(uint32_t)));
                    CHECK_CUDA(cudaMemset(bars.enter[g], 0, 64 * 4 * sizeof(uint32_t)));
                    CHECK_CUDA(cudaMemset(bars.exit[g],  0, 64 * 4 * sizeof(uint32_t)));
                }
                if (ok) {
                    // Numerical correctness check on 16 MB BF16
                    const size_t n_bf16 = 8192ULL * 1024ULL;
                    std::vector<__nv_bfloat16> hbuf(n_bf16);
                    for (int g = 0; g < NGPU; ++g) {
                        CHECK_CUDA(cudaSetDevice(g));
                        for (size_t i = 0; i < n_bf16; ++i) hbuf[i] = __float2bfloat16((float)(g + 1) + 0.125f * (float)(i % 8));
                        CHECK_CUDA(cudaMemcpy((void*)ucVA[g], hbuf.data(), n_bf16 * 2, cudaMemcpyHostToDevice));
                        CHECK_CUDA(cudaDeviceSynchronize());
                    }
                    uint32_t step = 1;
                    for (int g = 0; g < NGPU; ++g) {
                        CHECK_CUDA(cudaSetDevice(g));
                        p1_nvls_allreduce_bf16<<<16, 512, 0, comp_st[g]>>>((uint4*)mcVA[g], (n_bf16 * 2) / 16, g, step, bars);
                    }
                    for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comp_st[g])); }
                    nvls_max_err = 0.0;
                    for (int g = 0; g < NGPU; ++g) {
                        CHECK_CUDA(cudaSetDevice(g));
                        CHECK_CUDA(cudaMemcpy(hbuf.data(), (void*)ucVA[g], n_bf16 * 2, cudaMemcpyDeviceToHost));
                        for (size_t i = 0; i < n_bf16; i += 97) {
                            double e = fabs((double)__bfloat162float(hbuf[i]) - (10.0 + 0.5 * (double)(i % 8)));
                            if (e > nvls_max_err) nvls_max_err = e;
                        }
                    }
                    nvls_ok = (nvls_max_err < 1e-2);
                    printf("  NVLS BF16 AllReduce correctness check: max_abs_err=%.6f -> %s\n", nvls_max_err, nvls_ok ? "PASS" : "FAIL");
                    // Benchmark 16-SM and 32-SM on 64 MB BF16 across 5 seeds
                    const size_t nv4 = mc_sz / 16ULL;
                    for (int nb : {16, 32}) {
                        for (int s : SEEDS) {
                            const int reps = 40;
                            // Warmup
                            for (int w = 0; w < 5; ++w) {
                                step++;
                                for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); p1_nvls_allreduce_bf16<<<nb, 512, 0, comp_st[g]>>>((uint4*)mcVA[g], nv4, g, step, bars); }
                                for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comp_st[g])); }
                            }
                            auto t0 = std::chrono::steady_clock::now();
                            for (int r = 0; r < reps; ++r) {
                                step++;
                                for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); p1_nvls_allreduce_bf16<<<nb, 512, 0, comp_st[g]>>>((uint4*)mcVA[g], nv4, g, step, bars); }
                                for (int g = 0; g < NGPU; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comp_st[g])); }
                            }
                            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                            double algbw = (double)mc_sz * reps / dt / 1e9;
                            double busbw = 1.5 * algbw;
                            double bidir = 2.0 * algbw;
                            nvls_recs.push_back({nb, s, algbw, busbw, bidir});
                            if (s == 0) printf("  NVLS %2d-SM (64MB): algbw=%.1f GB/s, busbw=%.1f GB/s, bidir_equiv=%.1f GB/s\n", nb, algbw, busbw, bidir);
                        }
                    }
                }
                for (int g = 0; g < NGPU; ++g) {
                    cudaSetDevice(g);
                    if (bars.enter[g]) cudaFree(bars.enter[g]);
                    if (bars.exit[g])  cudaFree(bars.exit[g]);
                    if (mcVA[g]) { cuMemUnmap(mcVA[g], mc_sz); cuMemAddressFree(mcVA[g], mc_sz); }
                    if (ucVA[g]) { cuMemUnmap(ucVA[g], mc_sz); cuMemAddressFree(ucVA[g], mc_sz); }
                    if (pH[g]) cuMemRelease(pH[g]);
                }
                cuMemRelease(mcH);
            }
        }
    }

    // Helper to dump TrialRec vector as JSON array
    auto dump_trials = [](std::ofstream& f, const std::vector<TrialRec>& vec) {
        f << "[\n";
        for (size_t i = 0; i < vec.size(); ++i) {
            const auto& t = vec[i];
            f << "    {\"group\":\"" << t.group << "\",\"name\":\"" << t.name << "\",\"mode\":\"" << t.mode
              << "\",\"seed\":" << t.seed << ",\"ws_mb\":" << t.ws_mb << ",\"per_gpu\":[";
            for (int g = 0; g < 4; ++g) {
                f << "{\"g\":" << g << ",\"ms\":" << t.elapsed_ms[g] << ",\"bw_gbs\":" << t.comp_bw_gbs[g]
                  << ",\"tx_gbs\":" << t.tx_gbs[g] << ",\"rx_gbs\":" << t.rx_gbs[g]
                  << ",\"sm_clk\":" << t.sm_clk[g] << ",\"power_w\":" << t.power_w[g] << ",\"temp_c\":" << t.temp_c[g] << "}"
                  << (g < 3 ? "," : "");
            }
            f << "]}" << (i + 1 < vec.size() ? "," : "") << "\n";
        }
        f << "  ]";
    };

    // Write native Pillar 1 raw JSON (merged with Python Pillar 1A/1C GEMM overlap later)
    {
        std::ofstream f(out_dir + "/p1_native_raw.json");
        f << std::fixed << std::setprecision(4);
        f << "{\n";
        f << "  \"max_persisting_l2_bytes\": " << max_persist_l2 << ",\n";
        f << "  \"pin_bytes_used\": " << pin_bytes << ",\n";
        f << "  \"l2_cliff_trials\": "; dump_trials(f, l2_trials); f << ",\n";
        f << "  \"l2_pin_trials\": "; dump_trials(f, l2_pin_trials); f << ",\n";
        f << "  \"synth_specs\": [\n";
        for (size_t i = 0; i < synth_specs.size(); ++i) {
            const auto& sp = synth_specs[i];
            f << "    {\"name\":\"" << sp.name << "\",\"iso_bw_gbs\":" << sp.actual_iso_bw
              << ",\"target_bw_gbs\":" << sp.target_bw << ",\"grid\":" << sp.grid << ",\"block\":" << sp.block
              << ",\"p1\":" << sp.p1 << ",\"p2\":" << sp.p2 << ",\"passes\":" << sp.passes << "}"
              << (i + 1 < synth_specs.size() ? "," : "") << "\n";
        }
        f << "  ],\n";
        f << "  \"synth_trials\": "; dump_trials(f, synth_trials); f << ",\n";
        f << "  \"fullmesh_schedules\": [\n";
        for (size_t i = 0; i < mesh_recs.size(); ++i) {
            f << "    {\"schedule\":\"" << mesh_recs[i].sched << "\",\"seed\":" << mesh_recs[i].seed
              << ",\"bw_gbs\":" << mesh_recs[i].bw_gbs << "}" << (i + 1 < mesh_recs.size() ? "," : "") << "\n";
        }
        f << "  ],\n";
        f << "  \"nvls_isolated\": {\n";
        f << "    \"verified\": " << (nvls_ok ? "true" : "false") << ",\n";
        f << "    \"max_abs_err\": " << nvls_max_err << ",\n";
        f << "    \"runs\": [\n";
        for (size_t i = 0; i < nvls_recs.size(); ++i) {
            const auto& r = nvls_recs[i];
            f << "      {\"blocks\":" << r.blocks << ",\"seed\":" << r.seed
              << ",\"algbw_gbs\":" << r.algbw_gbs << ",\"busbw_gbs\":" << r.busbw_gbs
              << ",\"bidir_equiv_gbs\":" << r.bidir_equiv_gbs << "}" << (i + 1 < nvls_recs.size() ? "," : "") << "\n";
        }
        f << "    ]\n  }\n}\n";
    }

    nvml.stop();
    ce.destroy();
    for (int g = 0; g < NGPU; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        cudaFree(d_src[g]); cudaFree(d_dst[g]); cudaFree(d_sink[g]);
        cudaStreamDestroy(comp_st[g]); cudaEventDestroy(ev0[g]); cudaEventDestroy(ev1[g]);
    }
    printf("Pillar 1 native benchmark completed cleanly!\n");
    return 0;
}
