#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <atomic>
#include <thread>
#include <vector>
#include <chrono>

#define CHECK_C(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { fprintf(stderr, "[libce] CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return -1; } \
} while(0)

__global__ void p2p_sm16_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec4, int passes) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = __ldcg(&src[i]);
            __stcs(&dst[i], v);
        }
    }
}

namespace {
constexpr int NGPU = 4;
constexpr size_t CHUNK_BYTES = 64ULL * 1024 * 1024;
void* g_src[NGPU] = {};
void* g_dst[NGPU] = {};
cudaStream_t g_st[NGPU] = {};
cudaGraph_t g_graph[NGPU] = {};
cudaGraphExec_t g_gexec[NGPU] = {};
constexpr int GRAPH_REPS = 16;

std::atomic<bool> g_stop{false};
std::atomic<bool> g_in_win{false};
std::atomic<uint64_t> g_tx_bytes[NGPU];
std::vector<std::thread> g_workers;
int g_active_mode = 0; // 0=off, 1=ce_graph_100, 2=sm_p2p_16sm
bool g_inited = false;
}

extern "C" {

int ce_init() {
    if (g_inited) return 0;
    for (int g = 0; g < NGPU; ++g) {
        g_tx_bytes[g].store(0);
        CHECK_C(cudaSetDevice(g));
        for (int p = 0; p < NGPU; ++p) if (p != g) {
            cudaError_t pe = cudaDeviceEnablePeerAccess(p, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CHECK_C(pe);
            cudaGetLastError();
        }
        CHECK_C(cudaMalloc(&g_src[g], CHUNK_BYTES));
        CHECK_C(cudaMemset(g_src[g], 0x41 + g, CHUNK_BYTES));
        CHECK_C(cudaMalloc(&g_dst[g], CHUNK_BYTES));
        CHECK_C(cudaMemset(g_dst[g], 0x00, CHUNK_BYTES));
        CHECK_C(cudaStreamCreateWithFlags(&g_st[g], cudaStreamNonBlocking));
    }
    // Paired bidirectional (0<->1, 2<->3) captured in CUDA Graph
    for (int g = 0; g < NGPU; ++g) {
        int peer = g ^ 1;
        CHECK_C(cudaSetDevice(g));
        CHECK_C(cudaStreamBeginCapture(g_st[g], cudaStreamCaptureModeThreadLocal));
        for (int r = 0; r < GRAPH_REPS; ++r) {
            CHECK_C(cudaMemcpyAsync(g_dst[peer], g_src[g], CHUNK_BYTES, cudaMemcpyDeviceToDevice, g_st[g]));
        }
        CHECK_C(cudaStreamEndCapture(g_st[g], &g_graph[g]));
        CHECK_C(cudaGraphInstantiate(&g_gexec[g], g_graph[g], 0));
    }
    g_inited = true;
    return 0;
}

int ce_start(int mode, int pre_ms) {
    if (!g_inited) { if (ce_init() != 0) return -1; }
    g_active_mode = mode;
    if (mode == 0) return 0;
    g_stop.store(false);
    g_in_win.store(false);
    for (int g = 0; g < NGPU; ++g) g_tx_bytes[g].store(0);
    g_workers.clear();
    const size_t nv4 = CHUNK_BYTES / sizeof(uint4);
    for (int g = 0; g < NGPU; ++g) {
        g_workers.emplace_back([g, mode, nv4]() {
            cudaSetDevice(g);
            int peer = g ^ 1;
            cudaStream_t s = g_st[g];
            while (!g_stop.load(std::memory_order_relaxed)) {
                if (mode == 1) {
                    cudaGraphLaunch(g_gexec[g], s);
                    cudaStreamSynchronize(s);
                    if (g_in_win.load(std::memory_order_relaxed)) {
                        g_tx_bytes[g].fetch_add((uint64_t)CHUNK_BYTES * GRAPH_REPS, std::memory_order_relaxed);
                    }
                } else if (mode == 2) {
                    p2p_sm16_kernel<<<16, 512, 0, s>>>((const uint4*)g_src[g], (uint4*)g_dst[peer], nv4, 4);
                    cudaStreamSynchronize(s);
                    if (g_in_win.load(std::memory_order_relaxed)) {
                        g_tx_bytes[g].fetch_add((uint64_t)CHUNK_BYTES * 4ULL, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    if (pre_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(pre_ms));
    return 0;
}

void ce_begin_window() {
    for (int g = 0; g < NGPU; ++g) g_tx_bytes[g].store(0);
    g_in_win.store(true);
}

void ce_end_window(double window_s, double* out_bidir_gbs_4) {
    g_in_win.store(false);
    for (int g = 0; g < NGPU; ++g) {
        if (g_active_mode == 0 || window_s <= 0.0) {
            out_bidir_gbs_4[g] = 0.0;
        } else {
            int peer = g ^ 1;
            double tx = (double)g_tx_bytes[g].load();
            double rx = (double)g_tx_bytes[peer].load();
            out_bidir_gbs_4[g] = (tx + rx) / window_s / 1e9;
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

void ce_destroy() {
    ce_stop(0);
    if (!g_inited) return;
    for (int g = 0; g < NGPU; ++g) {
        cudaSetDevice(g);
        if (g_gexec[g]) cudaGraphExecDestroy(g_gexec[g]);
        if (g_graph[g]) cudaGraphDestroy(g_graph[g]);
        if (g_src[g]) cudaFree(g_src[g]);
        if (g_dst[g]) cudaFree(g_dst[g]);
        if (g_st[g]) cudaStreamDestroy(g_st[g]);
    }
    g_inited = false;
}

} // extern "C"
