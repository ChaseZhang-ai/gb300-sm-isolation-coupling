#include <cuda.h>
#include <cuda_runtime.h>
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

static double median_v(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Controlled HBM byte-intensity kernel: streams src -> dst (1 read + 1 write per uint4 = 32 B)
// with fma_iters float4 FMAs per uint4 element to dial HBM bandwidth to 100%, 50%, 25%
__global__ void hbm_intensity_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    size_t n_vec4,
    int passes,
    int fma_iters)
{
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
                    a = fmaf(a, 0.99999f, b);
                    b = fmaf(b, 0.99998f, c);
                    c = fmaf(c, 0.99997f, d);
                    d = fmaf(d, 0.99996f, a);
                }
                v.x = __float_as_uint(a);
                v.y = __float_as_uint(b);
                v.z = __float_as_uint(c);
                v.w = __float_as_uint(d);
            }
            __stcs(&dst[i], v);
        }
    }
}

// L2-cached working-set kernel: in-place cached read-modify-write over a W-MB buffer.
// Default global loads/stores cache in L2, keeping W <= 96 MB strictly L2-resident!
__global__ void l2_workingset_kernel(uint4* __restrict__ buf, size_t n_vec4, int passes) {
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

// Background 4-GPU Copy Engine traffic driver (0 SMs)
struct CeEngine {
    int ngpu = 4;
    size_t chunk_bytes = 64ULL * 1024 * 1024; // 64 MB per copy for fine-grained window accounting
    void* src[4][4] = {};
    void* dst[4][4] = {};
    cudaStream_t st[4][4] = {};
    cudaGraph_t graph[4] = {};
    cudaGraphExec_t graph_exec[4] = {};
    int graph_repeats = 16; // 16 back-to-back 64MB copies = 1GB per graph launch per GPU

    int mode = 0; // 0=off, 1=ce50, 2=ce100_eager, 3=ce100_graph
    int pattern = 0; // 0=ring (g->(g+1)%4), 1=paired (0<->1, 2<->3)
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> started{false};
    std::atomic<bool> in_window{false};
    std::atomic<uint64_t> window_tx_bytes[4];
    std::vector<std::thread> workers;

    void init() {
        for (int g = 0; g < ngpu; ++g) {
            window_tx_bytes[g].store(0);
            CHECK_CUDA(cudaSetDevice(g));
            for (int p = 0; p < ngpu; ++p) {
                if (p == g) continue;
                cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CHECK_CUDA(e);
                cudaGetLastError();
                CHECK_CUDA(cudaMalloc(&src[g][p], chunk_bytes));
                CHECK_CUDA(cudaMemset(src[g][p], 0x20 + g, chunk_bytes));
                CHECK_CUDA(cudaMalloc(&dst[g][p], chunk_bytes));
                CHECK_CUDA(cudaMemset(dst[g][p], 0x00, chunk_bytes));
                CHECK_CUDA(cudaStreamCreateWithFlags(&st[g][p], cudaStreamNonBlocking));
            }
        }
        // Auto-select best bidirectional CE pattern (ring vs paired)
        double bw_ring = probe_pattern(0);
        double bw_pair = probe_pattern(1);
        pattern = (bw_pair >= bw_ring) ? 1 : 0;
        printf("CE pattern auto-select: ring=%.1f GB/s, paired=%.1f GB/s -> using %s\n",
               bw_ring, bw_pair, pattern == 1 ? "paired(0<->1,2<->3)" : "ring(g->g+1)");

        // Capture CUDA graphs for AH4 graph mode
        for (int g = 0; g < ngpu; ++g) {
            int p = peer_for(g);
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaStreamBeginCapture(st[g][p], cudaStreamCaptureModeThreadLocal));
            for (int r = 0; r < graph_repeats; ++r) {
                CHECK_CUDA(cudaMemcpyAsync(dst[p][g], src[g][p], chunk_bytes, cudaMemcpyDeviceToDevice, st[g][p]));
            }
            CHECK_CUDA(cudaStreamEndCapture(st[g][p], &graph[g]));
            CHECK_CUDA(cudaGraphInstantiate(&graph_exec[g], graph[g], 0));
        }
    }

    int peer_for(int g) const {
        if (pattern == 1) return (g ^ 1); // 0<->1, 2<->3
        return (g + 1) % ngpu;
    }

    double probe_pattern(int pat) {
        int saved = pattern;
        pattern = pat;
        for (int g = 0; g < ngpu; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaDeviceSynchronize()); }
        auto t0 = std::chrono::steady_clock::now();
        const int passes = 32;
        for (int k = 0; k < passes; ++k) {
            for (int g = 0; g < ngpu; ++g) {
                int p = peer_for(g);
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaMemcpyPeerAsync(dst[p][g], p, src[g][p], g, chunk_bytes, st[g][p]));
            }
        }
        for (int g = 0; g < ngpu; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaDeviceSynchronize()); }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        pattern = saved;
        return 2.0 * (double)chunk_bytes * passes / dt / 1e9;
    }

    void start(int m) {
        mode = m;
        if (mode == 0) return;
        stop_flag.store(false);
        in_window.store(false);
        for (int g = 0; g < ngpu; ++g) window_tx_bytes[g].store(0);
        workers.clear();
        for (int g = 0; g < ngpu; ++g) {
            workers.emplace_back([this, g]() {
                CHECK_CUDA(cudaSetDevice(g));
                int p = peer_for(g);
                cudaStream_t s = st[g][p];
                while (!stop_flag.load(std::memory_order_relaxed)) {
                    if (mode == 3) {
                        CHECK_CUDA(cudaGraphLaunch(graph_exec[g], s));
                        CHECK_CUDA(cudaStreamSynchronize(s));
                        if (in_window.load(std::memory_order_relaxed)) {
                            window_tx_bytes[g].fetch_add((uint64_t)chunk_bytes * graph_repeats, std::memory_order_relaxed);
                        }
                    } else if (mode == 2) {
                        // Queue 4 copies then sync to keep CE pipeline saturated without deep backlog
                        for (int r = 0; r < 4; ++r) {
                            CHECK_CUDA(cudaMemcpyPeerAsync(dst[p][g], p, src[g][p], g, chunk_bytes, s));
                        }
                        CHECK_CUDA(cudaStreamSynchronize(s));
                        if (in_window.load(std::memory_order_relaxed)) {
                            window_tx_bytes[g].fetch_add((uint64_t)chunk_bytes * 4ULL, std::memory_order_relaxed);
                        }
                    } else if (mode == 1) {
                        // CE-50%: 4 copies (~0.35ms) + ~0.35ms sleep => ~50% NV18 duty cycle
                        auto tb0 = std::chrono::steady_clock::now();
                        for (int r = 0; r < 4; ++r) {
                            CHECK_CUDA(cudaMemcpyPeerAsync(dst[p][g], p, src[g][p], g, chunk_bytes, s));
                        }
                        CHECK_CUDA(cudaStreamSynchronize(s));
                        auto tb1 = std::chrono::steady_clock::now();
                        if (in_window.load(std::memory_order_relaxed)) {
                            window_tx_bytes[g].fetch_add((uint64_t)chunk_bytes * 4ULL, std::memory_order_relaxed);
                        }
                        auto dur = tb1 - tb0;
                        std::this_thread::sleep_for(dur);
                    }
                }
            });
        }
        // Nesting guarantee: CE runs >= 250 ms before compute starts
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }

    void begin_window() {
        for (int g = 0; g < ngpu; ++g) window_tx_bytes[g].store(0);
        in_window.store(true);
    }

    // Returns bidirectional (TX + RX = 2 * TX symmetric) GB/s per GPU during window
    std::vector<double> end_window(double window_s) {
        in_window.store(false);
        std::vector<double> out(ngpu, 0.0);
        if (mode == 0 || window_s <= 0.0) return out;
        for (int g = 0; g < ngpu; ++g) {
            int sender_to_g = (pattern == 1) ? (g ^ 1) : ((g + ngpu - 1) % ngpu);
            double tx = (double)window_tx_bytes[g].load();
            double rx = (double)window_tx_bytes[sender_to_g].load();
            out[g] = (tx + rx) / window_s / 1e9;
        }
        return out;
    }

    void stop() {
        if (mode == 0) return;
        // Nesting guarantee: CE keeps running >= 250 ms after compute ends
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        stop_flag.store(true);
        for (auto& th : workers) if (th.joinable()) th.join();
        workers.clear();
    }

    void destroy() {
        for (int g = 0; g < ngpu; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            if (graph_exec[g]) cudaGraphExecDestroy(graph_exec[g]);
            if (graph[g]) cudaGraphDestroy(graph[g]);
            for (int p = 0; p < ngpu; ++p) if (p != g) {
                cudaFree(src[g][p]); cudaFree(dst[g][p]); cudaStreamDestroy(st[g][p]);
            }
        }
    }
};

struct TrialRecord {
    int seed;
    std::string subexp;
    std::string workload;
    std::string ce_mode;
    std::string launch_mode;
    double working_set_mb;
    double elapsed_s_gpu[4];
    double comp_bw_gbs_gpu[4];
    double nvl_bw_gbs_gpu[4];
    double sm_clock_mhz_gpu[4];
    double power_w_gpu[4];
    double temp_c_gpu[4];
};

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : "artifacts";
    const int ngpu = 4;
    int sm_count = 152;
    CHECK_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));

    CeEngine ce;
    ce.init();
    NvmlSampler nvml(ngpu, 10);
    nvml.start();

    // Allocate 512 MB compute buffers per GPU
    const size_t max_bytes = 512ULL * 1024 * 1024;
    const size_t max_vec4 = max_bytes / sizeof(uint4);
    uint4* d_src[4] = {};
    uint4* d_dst[4] = {};
    cudaStream_t comp_st[4] = {};
    cudaEvent_t ev0[4], ev1[4];
    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMalloc(&d_src[g], max_bytes));
        CHECK_CUDA(cudaMalloc(&d_dst[g], max_bytes));
        CHECK_CUDA(cudaMemset(d_src[g], 0x3c, max_bytes));
        CHECK_CUDA(cudaMemset(d_dst[g], 0x00, max_bytes));
        CHECK_CUDA(cudaStreamCreateWithFlags(&comp_st[g], cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreate(&ev0[g]));
        CHECK_CUDA(cudaEventCreate(&ev1[g]));
    }
    int grid = sm_count * 16;

    // 3s thermal pre-warm across all 4 GPUs
    printf("Running 3s thermal pre-warm across all 4 GPUs...\n");
    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        hbm_intensity_kernel<<<grid, 256, 0, comp_st[g]>>>(d_src[g], d_dst[g], max_vec4, 1500, 0);
    }
    for (int g = 0; g < ngpu; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comp_st[g])); }

    // Calibrate HBM_100pct, HBM_50pct, HBM_25pct fma_iters and pass counts for >= 0.55 s active GPU time
    auto measure_hbm_bw = [&](int fma_iters, int passes) -> double {
        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaEventRecord(ev0[0], comp_st[0]));
        hbm_intensity_kernel<<<grid, 256, 0, comp_st[0]>>>(d_src[0], d_dst[0], max_vec4, passes, fma_iters);
        CHECK_CUDA(cudaEventRecord(ev1[0], comp_st[0]));
        CHECK_CUDA(cudaEventSynchronize(ev1[0]));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[0], ev1[0]));
        return 2.0 * (double)max_bytes * passes / (ms * 1e-3) / 1e9;
    };

    double bw_hbm100_cal = measure_hbm_bw(0, 100);
    printf("Calibrated HBM_100pct baseline on GPU0: %.1f GB/s\n", bw_hbm100_cal);

    auto tune_fma = [&](double target_frac) -> int {
        double target = bw_hbm100_cal * target_frac;
        int best_fma = 1;
        double best_err = 1e18;
        int lo = 1, hi = 256;
        for (int step = 0; step < 10; ++step) {
            int mid = (lo + hi) / 2;
            double bw = measure_hbm_bw(mid, 40);
            double err = std::abs(bw - target);
            if (err < best_err) { best_err = err; best_fma = mid; }
            if (bw > target) lo = mid + 1; else hi = mid - 1;
            if (lo > hi) break;
        }
        printf("  Tuned fma_iters=%d for %.0f%% target (%.1f GB/s -> actual %.1f GB/s)\n",
               best_fma, target_frac * 100.0, target, measure_hbm_bw(best_fma, 40));
        return best_fma;
    };

    int fma_100 = 0;
    int fma_50 = tune_fma(0.50);
    int fma_25 = tune_fma(0.25);

    auto cal_passes_hbm = [&](int fma) -> int {
        double bw = measure_hbm_bw(fma, 40);
        double sec_per_pass = (2.0 * (double)max_bytes) / (bw * 1e9);
        int p = (int)std::ceil(0.55 / sec_per_pass);
        return std::max(p, 40);
    };
    int passes_100 = cal_passes_hbm(fma_100);
    int passes_50 = cal_passes_hbm(fma_50);
    int passes_25 = cal_passes_hbm(fma_25);

    // Calibrate L2 working-set pass counts for >= 0.55 s active GPU time
    std::vector<int> l2_mb_list = {16, 32, 64, 96, 192, 512};
    std::map<int, int> l2_passes;
    for (int mb : l2_mb_list) {
        size_t bytes = (size_t)mb * 1024ULL * 1024ULL;
        size_t nv4 = bytes / sizeof(uint4);
        CHECK_CUDA(cudaSetDevice(0));
        // Pre-warm 3 passes
        l2_workingset_kernel<<<grid, 256, 0, comp_st[0]>>>(d_src[0], nv4, 3);
        int probe_p = std::max(10, (int)(2048 / mb));
        CHECK_CUDA(cudaEventRecord(ev0[0], comp_st[0]));
        l2_workingset_kernel<<<grid, 256, 0, comp_st[0]>>>(d_src[0], nv4, probe_p);
        CHECK_CUDA(cudaEventRecord(ev1[0], comp_st[0]));
        CHECK_CUDA(cudaEventSynchronize(ev1[0]));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[0], ev1[0]));
        double bw = 2.0 * (double)bytes * probe_p / (ms * 1e-3) / 1e9;
        double sec_per_p = (ms * 1e-3) / probe_p;
        int p = std::max(20, (int)std::ceil(0.55 / sec_per_p));
        l2_passes[mb] = p;
        printf("  Calibrated L2 W=%d MB: isolated BW=%.1f GB/s (%.2fx HBM100), passes=%d\n",
               mb, bw, bw / bw_hbm100_cal, p);
    }

    // Build condition list for 1a and 1b
    struct Cond {
        std::string subexp;
        std::string workload;
        std::string ce_name;
        int ce_mode; // 0=off, 1=ce50, 2=ce100_eager, 3=ce100_graph
        std::string launch_mode;
        int fma_iters;
        int passes;
        int ws_mb; // >0 for 1b
    };

    std::vector<Cond> conds;
    // Sub-experiment 1a: HBM_100pct, HBM_50pct, HBM_25pct x CE_0, CE_50, CE_100 (persistent + graph CE)
    auto add_1a = [&](const std::string& wl, int fma, int p) {
        conds.push_back({"1a", wl, "CE_0pct", 0, "persistent_graph", fma, p, 0});
        conds.push_back({"1a", wl, "CE_50pct", 1, "persistent_graph", fma, p, 0});
        conds.push_back({"1a", wl, "CE_100pct", 3, "persistent_graph", fma, p, 0});
    };
    add_1a("HBM_100pct", fma_100, passes_100);
    add_1a("HBM_50pct", fma_50, passes_50);
    add_1a("HBM_25pct", fma_25, passes_25);
    // AH4 control: HBM_100pct eager host launches (both isolated and CE_100pct eager)
    conds.push_back({"1a_ah4", "HBM_100pct", "CE_0pct", 0, "eager_stream_loop", fma_100, passes_100, 0});
    conds.push_back({"1a_ah4", "HBM_100pct", "CE_100pct", 2, "eager_stream_loop", fma_100, passes_100, 0});

    // Sub-experiment 1b: L2 working set sweep x CE_0, CE_50, CE_100
    for (int mb : l2_mb_list) {
        std::string wl = "L2_" + std::to_string(mb) + "MB";
        conds.push_back({"1b", wl, "CE_0pct", 0, "persistent_graph", 0, l2_passes[mb], mb});
        conds.push_back({"1b", wl, "CE_50pct", 1, "persistent_graph", 0, l2_passes[mb], mb});
        conds.push_back({"1b", wl, "CE_100pct", 3, "persistent_graph", 0, l2_passes[mb], mb});
    }

    std::vector<TrialRecord> records;
    const int seeds[] = {0, 1, 2, 3, 4};

    for (int seed : seeds) {
        std::vector<int> order(conds.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(1000 + seed);
        std::shuffle(order.begin(), order.end(), rng);
        printf("=== Channel 1a/1b Seed %d (%zu conditions) ===\n", seed, conds.size());
        fflush(stdout);

        for (size_t idx = 0; idx < order.size(); ++idx) {
            const auto& c = conds[order[idx]];
            // Warmup (>=10 iterations or 3 full L2 pre-warm passes)
            if (c.ws_mb == 0) {
                for (int g = 0; g < ngpu; ++g) {
                    CHECK_CUDA(cudaSetDevice(g));
                    hbm_intensity_kernel<<<grid, 256, 0, comp_st[g]>>>(d_src[g], d_dst[g], max_vec4, 10, c.fma_iters);
                }
            } else {
                size_t nv4 = ((size_t)c.ws_mb * 1024ULL * 1024ULL) / sizeof(uint4);
                for (int g = 0; g < ngpu; ++g) {
                    CHECK_CUDA(cudaSetDevice(g));
                    l2_workingset_kernel<<<grid, 256, 0, comp_st[g]>>>(d_src[g], nv4, 10);
                }
            }
            for (int g = 0; g < ngpu; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comp_st[g])); }

            // Start CE background (>=250 ms before compute)
            ce.start(c.ce_mode);

            // Re-warm L2 immediately before timing for 1b
            if (c.ws_mb > 0) {
                size_t nv4 = ((size_t)c.ws_mb * 1024ULL * 1024ULL) / sizeof(uint4);
                for (int g = 0; g < ngpu; ++g) {
                    CHECK_CUDA(cudaSetDevice(g));
                    l2_workingset_kernel<<<grid, 256, 0, comp_st[g]>>>(d_src[g], nv4, 3);
                }
                for (int g = 0; g < ngpu; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comp_st[g])); }
            }

            double t_nvml_0 = nvml.now_ms();
            auto tw0 = std::chrono::steady_clock::now();
            ce.begin_window();

            for (int g = 0; g < ngpu; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaEventRecord(ev0[g], comp_st[g]));
                if (c.ws_mb == 0) {
                    if (c.launch_mode == "eager_stream_loop") {
                        // Launch 100 individual host kernel calls
                        int chunk_p = std::max(1, c.passes / 100);
                        int rem_p = c.passes;
                        while (rem_p > 0) {
                            int lp = std::min(chunk_p, rem_p);
                            hbm_intensity_kernel<<<grid, 256, 0, comp_st[g]>>>(d_src[g], d_dst[g], max_vec4, lp, c.fma_iters);
                            rem_p -= lp;
                        }
                    } else {
                        hbm_intensity_kernel<<<grid, 256, 0, comp_st[g]>>>(d_src[g], d_dst[g], max_vec4, c.passes, c.fma_iters);
                    }
                } else {
                    size_t nv4 = ((size_t)c.ws_mb * 1024ULL * 1024ULL) / sizeof(uint4);
                    l2_workingset_kernel<<<grid, 256, 0, comp_st[g]>>>(d_src[g], nv4, c.passes);
                }
                CHECK_CUDA(cudaEventRecord(ev1[g], comp_st[g]));
            }
            for (int g = 0; g < ngpu; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaEventSynchronize(ev1[g])); }
            double win_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
            auto nvl_gbs = ce.end_window(win_s);
            double t_nvml_1 = nvml.now_ms();

            // Stop CE (>=250 ms after compute)
            ce.stop();

            auto nstats = nvml.summarize_window(t_nvml_0, t_nvml_1);
            TrialRecord rec{};
            rec.seed = seed;
            rec.subexp = c.subexp;
            rec.workload = c.workload;
            rec.ce_mode = c.ce_name;
            rec.launch_mode = c.launch_mode;
            rec.working_set_mb = (c.ws_mb > 0) ? (double)c.ws_mb : 1024.0;
            size_t total_comp_bytes = (c.ws_mb > 0)
                ? (2ULL * (size_t)c.ws_mb * 1024ULL * 1024ULL * (size_t)c.passes)
                : (2ULL * max_bytes * (size_t)c.passes);
            for (int g = 0; g < ngpu; ++g) {
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[g], ev1[g]));
                rec.elapsed_s_gpu[g] = ms * 1e-3;
                rec.comp_bw_gbs_gpu[g] = (double)total_comp_bytes / rec.elapsed_s_gpu[g] / 1e9;
                rec.nvl_bw_gbs_gpu[g] = nvl_gbs[g];
                rec.sm_clock_mhz_gpu[g] = nstats[g].mean_sm_clock_mhz;
                rec.power_w_gpu[g] = nstats[g].mean_power_w;
                rec.temp_c_gpu[g] = nstats[g].mean_temp_c;
            }
            records.push_back(rec);

            // Clear old NVML samples periodically to keep memory tiny
            nvml.clear();
            // 0.5 s inter-trial cooldown for short 0.55 s microbenchmarks (full 2.0 s used in Ch 4)
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
    }

    // Write ch12_hbm_l2_overlap.json (raw per-seed per-GPU records + summary computed cleanly in Python aggregator too)
    {
        std::ofstream f(out_dir + "/ch12_hbm_l2_overlap.json");
        f << std::fixed << std::setprecision(4);
        f << "{\n";
        f << "  \"ce_pattern\": \"" << (ce.pattern == 1 ? "paired_bidir" : "ring_bidir") << "\",\n";
        f << "  \"calibrated_hbm100_gbs\": " << bw_hbm100_cal << ",\n";
        f << "  \"fma_iters\": {\"HBM_100pct\": " << fma_100 << ", \"HBM_50pct\": " << fma_50 << ", \"HBM_25pct\": " << fma_25 << "},\n";
        f << "  \"trials\": [\n";
        for (size_t i = 0; i < records.size(); ++i) {
            const auto& r = records[i];
            f << "    {\"seed\": " << r.seed
              << ", \"subexp\": \"" << r.subexp << "\""
              << ", \"workload\": \"" << r.workload << "\""
              << ", \"ce_mode\": \"" << r.ce_mode << "\""
              << ", \"launch_mode\": \"" << r.launch_mode << "\""
              << ", \"working_set_mb\": " << r.working_set_mb
              << ", \"elapsed_s\": [" << r.elapsed_s_gpu[0] << "," << r.elapsed_s_gpu[1] << "," << r.elapsed_s_gpu[2] << "," << r.elapsed_s_gpu[3] << "]"
              << ", \"comp_bw_gbs\": [" << r.comp_bw_gbs_gpu[0] << "," << r.comp_bw_gbs_gpu[1] << "," << r.comp_bw_gbs_gpu[2] << "," << r.comp_bw_gbs_gpu[3] << "]"
              << ", \"nvl_bw_gbs\": [" << r.nvl_bw_gbs_gpu[0] << "," << r.nvl_bw_gbs_gpu[1] << "," << r.nvl_bw_gbs_gpu[2] << "," << r.nvl_bw_gbs_gpu[3] << "]"
              << ", \"sm_clock_mhz\": [" << r.sm_clock_mhz_gpu[0] << "," << r.sm_clock_mhz_gpu[1] << "," << r.sm_clock_mhz_gpu[2] << "," << r.sm_clock_mhz_gpu[3] << "]"
              << ", \"power_w\": [" << r.power_w_gpu[0] << "," << r.power_w_gpu[1] << "," << r.power_w_gpu[2] << "," << r.power_w_gpu[3] << "]"
              << ", \"temp_c\": [" << r.temp_c_gpu[0] << "," << r.temp_c_gpu[1] << "," << r.temp_c_gpu[2] << "," << r.temp_c_gpu[3] << "]}"
              << (i + 1 < records.size() ? "," : "") << "\n";
        }
        f << "  ]\n";
        f << "}\n";
    }

    nvml.stop();
    ce.destroy();
    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        cudaFree(d_src[g]); cudaFree(d_dst[g]);
        cudaStreamDestroy(comp_st[g]); cudaEventDestroy(ev0[g]); cudaEventDestroy(ev1[g]);
    }
    printf("Channel 1a/1b completed successfully (%zu trials).\n", records.size());
    return 0;
}
