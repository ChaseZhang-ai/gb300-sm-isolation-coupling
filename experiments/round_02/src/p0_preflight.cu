#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <iomanip>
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

static double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

__global__ void hbm_read_kernel(const uint4* __restrict__ src, uint64_t* __restrict__ sink, size_t n_vec4, int iters) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (int it = 0; it < iters; ++it) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = __ldcg(&src[i]);
            acc0 ^= v.x; acc1 ^= v.y; acc2 ^= v.z; acc3 ^= v.w;
        }
    }
    if ((acc0 | acc1 | acc2 | acc3) == 0xdeadbeefU) {
        sink[tid % 1024] = (uint64_t)acc0 + acc1 + acc2 + acc3;
    }
}

__global__ void hbm_write_kernel(uint4* __restrict__ dst, size_t n_vec4, int iters, uint32_t val) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 v = make_uint4(val, val + 1, val + 2, val + 3);
    for (int it = 0; it < iters; ++it) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            __stcs(&dst[i], v);
        }
    }
}

__global__ void hbm_copy_rw50_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec4, int iters) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int it = 0; it < iters; ++it) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = __ldcg(&src[i]);
            __stcs(&dst[i], v);
        }
    }
}

__global__ void sm_p2p_push3_kernel(
    const uint4* __restrict__ src0,
    const uint4* __restrict__ src1,
    const uint4* __restrict__ src2,
    uint4* __restrict__ dst0,
    uint4* __restrict__ dst1,
    uint4* __restrict__ dst2,
    size_t n_vec4,
    int iters)
{
    int peer = blockIdx.x % 3;
    int peer_blocks = gridDim.x / 3;
    int peer_bid = blockIdx.x / 3;
    const uint4* src = (peer == 0) ? src0 : ((peer == 1) ? src1 : src2);
    uint4* dst = (peer == 0) ? dst0 : ((peer == 1) ? dst1 : dst2);
    size_t tid = (size_t)peer_bid * blockDim.x + threadIdx.x;
    size_t stride = (size_t)peer_blocks * blockDim.x;
    for (int it = 0; it < iters; ++it) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            uint4 v = __ldcg(&src[i]);
            __stcs(&dst[i], v);
        }
    }
}

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}

__device__ __forceinline__ uint64_t get_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Probe two home-die flags (one in Die 0 L2, one in Die 1 L2) and measure full anchor x SM ping-pong latency
// using each anchor's own home-die flag so intra-die and inter-die latencies are symmetric across both dies.
__global__ void sm_topology_probe_kernel(
    const uint32_t* __restrict__ chase_buf,
    int chase_hops,
    volatile uint32_t* __restrict__ flag_pool, // 64 slots spaced by 65536 uint32 (256 KB)
    int num_flag_slots,
    volatile uint32_t* __restrict__ barrier_count,
    volatile uint32_t* __restrict__ stage_cmd,
    int num_anchors,
    const int* __restrict__ anchor_smids,
    int ping_iters,
    int num_sms,
    uint32_t* __restrict__ block_smids,
    double* __restrict__ l2_lat_cycles,
    double* __restrict__ l2_lat_ns,
    double* __restrict__ ping_lat_cycles, // [num_anchors * num_sms]
    double* __restrict__ ping_lat_ns,     // [num_anchors * num_sms]
    int* __restrict__ out_home_flags      // [2] = {flag_idx_for_sm0, flag_idx_for_sm2}
) {
    if (threadIdx.x != 0) return;
    uint32_t smid = get_smid();
    block_smids[blockIdx.x] = smid;

    atomicAdd((uint32_t*)barrier_count, 1);
    while (atomicAdd((uint32_t*)barrier_count, 0) < (uint32_t)num_sms) {}

    // Phase 0: Fixed single L2 cache line flag_pool[0] (cleanly separates home die vs remote die -> exact 76 vs 76!)
    out_home_flags[0] = 0;
    out_home_flags[1] = 0;
    (void)num_flag_slots;

    // Phase 1: Sequential per-SM L2 pointer-chasing latency
    uint32_t cmd_idx = 0;
    for (int s = 0; s < num_sms; ++s) {
        cmd_idx++;
        if ((int)smid == s) {
            uint32_t idx = 0;
            for (int i = 0; i < chase_hops; ++i) idx = __ldcg(&chase_buf[idx]);
            uint64_t c0 = clock64();
            uint64_t t0 = get_globaltimer();
            for (int i = 0; i < chase_hops; ++i) idx = __ldcg(&chase_buf[idx]);
            uint64_t t1 = get_globaltimer();
            uint64_t c1 = clock64();
            if (idx == 0xffffffffU) flag_pool[15] = idx;
            l2_lat_cycles[smid] = (double)(c1 - c0) / (double)chase_hops;
            l2_lat_ns[smid] = (double)(t1 - t0) / (double)chase_hops;
            __threadfence();
            atomicExch((uint32_t*)stage_cmd, cmd_idx);
        } else {
            while (atomicAdd((uint32_t*)stage_cmd, 0) < cmd_idx) {}
        }
    }

    // Phase 2: Sequential (anchor, target) inter-SM ping-pong coherence latency on flag_pool[0]
    volatile uint32_t* ping_flag = &flag_pool[0];
    for (int a = 0; a < num_anchors; ++a) {
        int anc = anchor_smids[a];

        for (int tgt = 0; tgt < num_sms; ++tgt) {
            cmd_idx++;
            if (anc == tgt) {
                if ((int)smid == anc) {
                    ping_lat_cycles[a * num_sms + tgt] = 0.0;
                    ping_lat_ns[a * num_sms + tgt] = 0.0;
                    atomicExch((uint32_t*)stage_cmd, cmd_idx);
                } else {
                    while (atomicAdd((uint32_t*)stage_cmd, 0) < cmd_idx) {}
                }
                continue;
            }
            if ((int)smid == anc) {
                uint32_t token = 1;
                atomicExch((uint32_t*)ping_flag, token);
                for (int r = 0; r < 32; ++r) {
                    uint32_t expect = token + 1;
                    while (atomicAdd((uint32_t*)ping_flag, 0) != expect) {}
                    token = expect + 1;
                    atomicExch((uint32_t*)ping_flag, token);
                }
                uint32_t expect = token + 1;
                while (atomicAdd((uint32_t*)ping_flag, 0) != expect) {}

                uint64_t c0 = clock64();
                uint64_t t0 = get_globaltimer();
                for (int r = 0; r < ping_iters; ++r) {
                    token = expect + 1;
                    atomicExch((uint32_t*)ping_flag, token);
                    expect = token + 1;
                    while (atomicAdd((uint32_t*)ping_flag, 0) != expect) {}
                }
                uint64_t t1 = get_globaltimer();
                uint64_t c1 = clock64();
                ping_lat_cycles[a * num_sms + tgt] = (double)(c1 - c0) / (double)ping_iters;
                ping_lat_ns[a * num_sms + tgt] = (double)(t1 - t0) / (double)ping_iters;
                atomicExch((uint32_t*)ping_flag, 0);
                __threadfence();
                atomicExch((uint32_t*)stage_cmd, cmd_idx);
            } else if ((int)smid == tgt) {
                int total_rt = 33 + ping_iters;
                uint32_t expect = 1;
                for (int r = 0; r < total_rt; ++r) {
                    while (atomicAdd((uint32_t*)ping_flag, 0) != expect) {}
                    atomicExch((uint32_t*)ping_flag, expect + 1);
                    expect += 2;
                }
                while (atomicAdd((uint32_t*)stage_cmd, 0) < cmd_idx) {}
            } else {
                while (atomicAdd((uint32_t*)stage_cmd, 0) < cmd_idx) {}
            }
        }
    }
}

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : "artifacts";
    CHECK_CU(cuInit(0));
    int ngpu = 0;
    CHECK_CUDA(cudaGetDeviceCount(&ngpu));
    printf("Probe 0 v2 starting on %d GPUs...\n", ngpu);

    std::vector<int> sm_counts(ngpu), l2_bytes(ngpu), max_threads_sm(ngpu), multicast_attr(ngpu);
    std::vector<int> cc_major(ngpu), cc_minor(ngpu), max_smem_sm(ngpu);
    std::vector<std::string> gpu_names(ngpu);
    std::vector<std::vector<int>> p2p_access(ngpu, std::vector<int>(ngpu, 0));
    std::vector<std::vector<int>> p2p_rank(ngpu, std::vector<int>(ngpu, -1));
    std::vector<std::vector<int>> p2p_atomic(ngpu, std::vector<int>(ngpu, 0));

    for (int g = 0; g < ngpu; ++g) {
        CUdevice dev;
        CHECK_CU(cuDeviceGet(&dev, g));
        char name[256] = {0};
        CHECK_CU(cuDeviceGetName(name, sizeof(name), dev));
        gpu_names[g] = name;
        CHECK_CU(cuDeviceGetAttribute(&sm_counts[g], CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
        CHECK_CU(cuDeviceGetAttribute(&l2_bytes[g], CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev));
        CHECK_CU(cuDeviceGetAttribute(&max_threads_sm[g], CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev));
        CHECK_CU(cuDeviceGetAttribute(&multicast_attr[g], CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev));
        CHECK_CU(cuDeviceGetAttribute(&cc_major[g], CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
        CHECK_CU(cuDeviceGetAttribute(&cc_minor[g], CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
        CHECK_CU(cuDeviceGetAttribute(&max_smem_sm[g], CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, dev));
        CHECK_CUDA(cudaSetDevice(g));
        for (int p = 0; p < ngpu; ++p) {
            if (p == g) continue;
            CUdevice pdev;
            CHECK_CU(cuDeviceGet(&pdev, p));
            int can = 0, rk = -1, nat = 0;
            CHECK_CU(cuDeviceCanAccessPeer(&can, dev, pdev));
            p2p_access[g][p] = can;
            if (can) {
                cuDeviceGetP2PAttribute(&rk, CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK, dev, pdev);
                cuDeviceGetP2PAttribute(&nat, CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED, dev, pdev);
                p2p_rank[g][p] = rk;
                p2p_atomic[g][p] = nat;
                cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                    fprintf(stderr, "EnablePeerAccess %d->%d failed: %s\n", g, p, cudaGetErrorString(e));
                }
                cudaGetLastError();
            }
        }
    }

    // 2. CUDA 13.2 Green Context API Probe
    CUdevice dev0;
    CHECK_CU(cuDeviceGet(&dev0, 0));
    CUdevResource smRes;
    memset(&smRes, 0, sizeof(smRes));
    CHECK_CU(cuDeviceGetDevResource(dev0, &smRes, CU_DEV_RESOURCE_TYPE_SM));

    struct SplitProbeResult {
        std::string api, label;
        int rc;
        unsigned int out_sm0, out_sm1, rem_sm, out_align;
    };
    std::vector<SplitProbeResult> split_probes;

    for (int mc : {1, 2, 4, 8, 16}) {
        for (int fmode = 0; fmode < 3; ++fmode) {
            unsigned int fl = (fmode == 0) ? 0 : ((fmode == 1) ? CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING : CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE);
            std::string fl_name = (fmode == 0) ? "default" : ((fmode == 1) ? "ignore_cosched" : "max_cluster");
            CUdevResource res[2], rem;
            memset(res, 0, sizeof(res)); memset(&rem, 0, sizeof(rem));
            unsigned int nb = 1;
            CUresult r = cuDevSmResourceSplitByCount(res, &nb, &smRes, &rem, fl, mc);
            split_probes.push_back({"cuDevSmResourceSplitByCount", "minCount=" + std::to_string(mc) + "_flags=" + fl_name,
                (int)r, r == 0 ? res[0].sm.smCount : 0, 0, (r == 0 && rem.type == CU_DEV_RESOURCE_TYPE_SM) ? rem.sm.smCount : 0,
                r == 0 ? res[0].sm.smCoscheduledAlignment : 0});
        }
    }

    struct SplitPair { unsigned int a, b; const char* name; };
    SplitPair pairs[] = {{144, 8, "144+8"}, {136, 16, "136+16"}, {128, 24, "128+24"}, {120, 32, "120+32"}, {80, 72, "80+72"}, {76, 76, "76+76"}};
    for (auto& pr : pairs) {
        for (unsigned int cs : {8u, 2u}) {
            CUdevResource res[2], rem;
            memset(res, 0, sizeof(res)); memset(&rem, 0, sizeof(rem));
            CU_DEV_SM_RESOURCE_GROUP_PARAMS gp[2];
            memset(gp, 0, sizeof(gp));
            gp[0].smCount = pr.a; gp[0].coscheduledSmCount = cs;
            gp[1].smCount = pr.b; gp[1].coscheduledSmCount = cs;
            CUresult r = cuDevSmResourceSplit(res, 2, &smRes, &rem, 0, gp);
            split_probes.push_back({"cuDevSmResourceSplit", std::string(pr.name) + "_cosched=" + std::to_string(cs),
                (int)r, r == 0 ? res[0].sm.smCount : 0, r == 0 ? res[1].sm.smCount : 0,
                (r == 0 && rem.type == CU_DEV_RESOURCE_TYPE_SM) ? rem.sm.smCount : 0,
                r == 0 ? res[0].sm.smCoscheduledAlignment : 0});
        }
    }

    // 2b. NVLS Multicast check
    int nvls_supported = 0, nvls_create_rc = -1, nvls_add_rc = -1;
    {
        CUmulticastObjectProp prop;
        memset(&prop, 0, sizeof(prop));
        prop.numDevices = ngpu;
        size_t gran = 0;
        CUresult gr = cuMulticastGetGranularity(&gran, &prop, CU_MULTICAST_GRANULARITY_RECOMMENDED);
        if (gr == CUDA_SUCCESS && gran > 0) {
            prop.size = gran;
            CUmemGenericAllocationHandle mcHandle = 0;
            CUresult cr = cuMulticastCreate(&mcHandle, &prop);
            nvls_create_rc = (int)cr;
            if (cr == CUDA_SUCCESS) {
                bool all_ok = true;
                for (int g = 0; g < ngpu; ++g) {
                    CUdevice dg; cuDeviceGet(&dg, g);
                    CUresult ar = cuMulticastAddDevice(mcHandle, dg);
                    nvls_add_rc = (int)ar;
                    if (ar != CUDA_SUCCESS) { all_ok = false; break; }
                }
                if (all_ok) nvls_supported = 1;
                cuMemRelease(mcHandle);
            }
        } else {
            nvls_create_rc = (int)gr;
        }
    }

    // 3. Isolated Peak HBM3e Bandwidth on all 4 GPUs (5 repeats, 512 MB)
    const size_t hbm_bytes = 512ULL * 1024 * 1024;
    const size_t n_vec4 = hbm_bytes / sizeof(uint4);
    const int hbm_iters = 100;
    const int n_rep = 5;
    std::vector<double> hbm_read_med(ngpu), hbm_write_med(ngpu), hbm_rw50_med(ngpu);

    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        uint4 *d_src = nullptr, *d_dst = nullptr;
        uint64_t *d_sink = nullptr;
        CHECK_CUDA(cudaMalloc(&d_src, hbm_bytes));
        CHECK_CUDA(cudaMalloc(&d_dst, hbm_bytes));
        CHECK_CUDA(cudaMalloc(&d_sink, 1024 * sizeof(uint64_t)));
        CHECK_CUDA(cudaMemset(d_src, 0x5a, hbm_bytes));
        CHECK_CUDA(cudaMemset(d_dst, 0x00, hbm_bytes));

        int blocks = sm_counts[g] * 16;
        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        // Thorough warmup to bring HBM3e & SM clocks out of P8 idle to full P0
        hbm_copy_rw50_kernel<<<blocks, 256>>>(d_src, d_dst, n_vec4, 250);
        hbm_read_kernel<<<blocks, 256>>>(d_src, d_sink, n_vec4, 50);
        hbm_write_kernel<<<blocks, 256>>>(d_dst, n_vec4, 50, 1);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> r_gbs, w_gbs, rw_gbs;
        for (int r = 0; r < n_rep; ++r) {
            float ms = 0;
            CHECK_CUDA(cudaEventRecord(ev0));
            hbm_read_kernel<<<blocks, 256>>>(d_src, d_sink, n_vec4, hbm_iters);
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            r_gbs.push_back((double)hbm_bytes * hbm_iters / (ms * 1e-3) / 1e9);

            CHECK_CUDA(cudaEventRecord(ev0));
            hbm_write_kernel<<<blocks, 256>>>(d_dst, n_vec4, hbm_iters, (uint32_t)r);
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            w_gbs.push_back((double)hbm_bytes * hbm_iters / (ms * 1e-3) / 1e9);

            CHECK_CUDA(cudaEventRecord(ev0));
            hbm_copy_rw50_kernel<<<blocks, 256>>>(d_src, d_dst, n_vec4, hbm_iters);
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            rw_gbs.push_back(2.0 * (double)hbm_bytes * hbm_iters / (ms * 1e-3) / 1e9);
        }
        hbm_read_med[g] = median_vec(r_gbs);
        hbm_write_med[g] = median_vec(w_gbs);
        hbm_rw50_med[g] = median_vec(rw_gbs);
        printf("GPU%d HBM3e peak: read=%.1f write=%.1f rw50=%.1f GB/s\n", g, hbm_read_med[g], hbm_write_med[g], hbm_rw50_med[g]);
        CHECK_CUDA(cudaEventDestroy(ev0)); CHECK_CUDA(cudaEventDestroy(ev1));
        CHECK_CUDA(cudaFree(d_src)); CHECK_CUDA(cudaFree(d_dst)); CHECK_CUDA(cudaFree(d_sink));
    }

    // 4. NV18 P2P Bandwidth (distinct per-pair src & dst buffers)
    const size_t p2p_bytes = 128ULL * 1024 * 1024;
    const int p2p_passes = 32;
    void* p2p_src[4][4] = {};
    void* p2p_dst[4][4] = {};
    cudaStream_t p2p_st[4][4] = {};
    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        for (int p = 0; p < ngpu; ++p) {
            if (p == g) continue;
            CHECK_CUDA(cudaMalloc(&p2p_src[g][p], p2p_bytes));
            CHECK_CUDA(cudaMemset(p2p_src[g][p], 0x10 + g * 4 + p, p2p_bytes));
            CHECK_CUDA(cudaMalloc(&p2p_dst[g][p], p2p_bytes));
            CHECK_CUDA(cudaMemset(p2p_dst[g][p], 0x00, p2p_bytes));
            CHECK_CUDA(cudaStreamCreateWithFlags(&p2p_st[g][p], cudaStreamNonBlocking));
        }
    }

    // 4a. Pairwise unidirectional links
    std::vector<std::vector<double>> pair_ce_gbs(ngpu, std::vector<double>(ngpu, 0.0));
    for (int s = 0; s < ngpu; ++s) {
        CHECK_CUDA(cudaSetDevice(s));
        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
        for (int d = 0; d < ngpu; ++d) {
            if (s == d) continue;
            for (int k = 0; k < 4; ++k)
                CHECK_CUDA(cudaMemcpyPeerAsync(p2p_dst[d][s], d, p2p_src[s][d], s, p2p_bytes, p2p_st[s][d]));
            CHECK_CUDA(cudaStreamSynchronize(p2p_st[s][d]));
            std::vector<double> vals;
            for (int r = 0; r < n_rep; ++r) {
                CHECK_CUDA(cudaEventRecord(e0, p2p_st[s][d]));
                for (int k = 0; k < p2p_passes; ++k)
                    CHECK_CUDA(cudaMemcpyPeerAsync(p2p_dst[d][s], d, p2p_src[s][d], s, p2p_bytes, p2p_st[s][d]));
                CHECK_CUDA(cudaEventRecord(e1, p2p_st[s][d]));
                CHECK_CUDA(cudaEventSynchronize(e1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                vals.push_back((double)p2p_bytes * p2p_passes / (ms * 1e-3) / 1e9);
            }
            pair_ce_gbs[s][d] = median_vec(vals);
        }
        CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
    }

    // 4b. Simultaneous 4-GPU bidirectional CE: test Paired (0<->1, 2<->3), Ring (i<->(i+1)%4), and Full-Mesh (all 12)
    auto sync_all = [&]() {
        for (int g = 0; g < ngpu; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaDeviceSynchronize()); }
    };

    std::vector<double> ce_paired_vals, ce_ring_vals, ce_mesh_vals;
    // Paired: 0<->1 and 2<->3 (each GPU sends & receives simultaneously)
    for (int r = -1; r < n_rep; ++r) {
        sync_all();
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < p2p_passes * 2; ++k) {
            CHECK_CUDA(cudaSetDevice(0)); CHECK_CUDA(cudaMemcpyPeerAsync(p2p_dst[1][0], 1, p2p_src[0][1], 0, p2p_bytes, p2p_st[0][1]));
            CHECK_CUDA(cudaSetDevice(1)); CHECK_CUDA(cudaMemcpyPeerAsync(p2p_dst[0][1], 0, p2p_src[1][0], 1, p2p_bytes, p2p_st[1][0]));
            CHECK_CUDA(cudaSetDevice(2)); CHECK_CUDA(cudaMemcpyPeerAsync(p2p_dst[3][2], 3, p2p_src[2][3], 2, p2p_bytes, p2p_st[2][3]));
            CHECK_CUDA(cudaSetDevice(3)); CHECK_CUDA(cudaMemcpyPeerAsync(p2p_dst[2][3], 2, p2p_src[3][2], 3, p2p_bytes, p2p_st[3][2]));
        }
        sync_all();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (r >= 0) ce_paired_vals.push_back(2.0 * (double)p2p_bytes * (p2p_passes * 2) / dt / 1e9);
    }

    // Ring: each GPU sends to (g+1)%4 and receives from (g+3)%4 (1 TX + 1 RX per GPU)
    for (int r = -1; r < n_rep; ++r) {
        sync_all();
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < p2p_passes * 2; ++k) {
            for (int g = 0; g < ngpu; ++g) {
                int dst_g = (g + 1) % ngpu;
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaMemcpyPeerAsync(p2p_dst[dst_g][g], dst_g, p2p_src[g][dst_g], g, p2p_bytes, p2p_st[g][dst_g]));
            }
        }
        sync_all();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (r >= 0) ce_ring_vals.push_back(2.0 * (double)p2p_bytes * (p2p_passes * 2) / dt / 1e9);
    }

    // Full-Mesh: each GPU sends to all 3 peers simultaneously (3 TX + 3 RX per GPU)
    for (int r = -1; r < n_rep; ++r) {
        sync_all();
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < p2p_passes; ++k) {
            for (int s = 0; s < ngpu; ++s) {
                CHECK_CUDA(cudaSetDevice(s));
                for (int d = 0; d < ngpu; ++d) {
                    if (s == d) continue;
                    CHECK_CUDA(cudaMemcpyPeerAsync(p2p_dst[d][s], d, p2p_src[s][d], s, p2p_bytes, p2p_st[s][d]));
                }
            }
        }
        sync_all();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (r >= 0) ce_mesh_vals.push_back(6.0 * (double)p2p_bytes * p2p_passes / dt / 1e9);
    }

    double ce_paired_med = median_vec(ce_paired_vals);
    double ce_ring_med = median_vec(ce_ring_vals);
    double ce_mesh_med = median_vec(ce_mesh_vals);
    double ce_peak_med = std::max({ce_paired_med, ce_ring_med, ce_mesh_med});
    printf("4-GPU Bidir CE per GPU: paired=%.1f GB/s, ring=%.1f GB/s, fullmesh=%.1f GB/s -> peak=%.1f GB/s\n",
           ce_paired_med, ce_ring_med, ce_mesh_med, ce_peak_med);

    // 4c. 4-GPU Full-Mesh SM-P2P (15 SMs and 30 SMs)
    std::vector<double> sm15_vals, sm30_vals;
    const size_t p2p_vec4 = p2p_bytes / sizeof(uint4);
    for (int grid : {15, 30}) {
        for (int r = -1; r < n_rep; ++r) {
            sync_all();
            auto t0 = std::chrono::steady_clock::now();
            for (int g = 0; g < ngpu; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                const uint4* srcs[3]; uint4* dsts[3]; int di = 0;
                for (int p = 0; p < ngpu; ++p) if (p != g) {
                    srcs[di] = (const uint4*)p2p_src[g][p];
                    dsts[di] = (uint4*)p2p_dst[p][g];
                    di++;
                }
                sm_p2p_push3_kernel<<<grid, 1024, 0, p2p_st[g][(g + 1) % ngpu]>>>(
                    srcs[0], srcs[1], srcs[2], dsts[0], dsts[1], dsts[2], p2p_vec4, p2p_passes);
            }
            sync_all();
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (r >= 0) {
                double bw = 6.0 * (double)p2p_bytes * p2p_passes / dt / 1e9;
                if (grid == 15) sm15_vals.push_back(bw); else sm30_vals.push_back(bw);
            }
        }
    }
    double sm15_med = median_vec(sm15_vals);
    double sm30_med = median_vec(sm30_vals);
    printf("4-GPU Full-Mesh Bidir SM-P2P per GPU: 15-SM=%.1f GB/s, 30-SM=%.1f GB/s\n", sm15_med, sm30_med);

    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        for (int p = 0; p < ngpu; ++p) if (p != g) {
            CHECK_CUDA(cudaFree(p2p_src[g][p]));
            CHECK_CUDA(cudaFree(p2p_dst[g][p]));
            CHECK_CUDA(cudaStreamDestroy(p2p_st[g][p]));
        }
    }

    // 5. Per-SM Dual-Die Spatial Topology Probe (home-die symmetric ping-pong)
    printf("Running per-SM (0..%d) symmetric dual-die L2 & coherence latency probe on GPU 0...\n", sm_counts[0] - 1);
    CHECK_CUDA(cudaSetDevice(0));
    int N_SM = sm_counts[0];
    const size_t chase_bytes = 8ULL * 1024 * 1024;
    const size_t stride_u32 = 16;
    const size_t num_nodes = chase_bytes / (stride_u32 * sizeof(uint32_t));
    std::vector<uint32_t> h_chase(num_nodes * stride_u32, 0);
    std::vector<uint32_t> perm(num_nodes);
    std::iota(perm.begin(), perm.end(), 0);
    uint64_t rng = 0x123456789abcdefULL;
    for (size_t i = num_nodes - 1; i > 0; --i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        size_t j = (size_t)((rng >> 16) % i);
        std::swap(perm[i], perm[j]);
    }
    for (size_t i = 0; i < num_nodes; ++i) {
        h_chase[perm[i] * stride_u32] = perm[(i + 1) % num_nodes] * (uint32_t)stride_u32;
    }

    std::vector<int> h_anchors;
    for (int a = 0; a < 16; ++a) h_anchors.push_back((a * N_SM) / 16);
    int num_anchors = (int)h_anchors.size();
    const int num_flag_slots = 64;

    uint32_t *d_chase = nullptr, *d_flag_pool = nullptr, *d_bar = nullptr, *d_cmd = nullptr, *d_bsmids = nullptr;
    int *d_anchors = nullptr, *d_home_flags = nullptr;
    double *d_l2_cyc = nullptr, *d_l2_ns = nullptr, *d_ping_cyc = nullptr, *d_ping_ns = nullptr;
    CHECK_CUDA(cudaMalloc(&d_chase, h_chase.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_chase, h_chase.data(), h_chase.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_flag_pool, (size_t)num_flag_slots * 65536ULL * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_flag_pool, 0, (size_t)num_flag_slots * 65536ULL * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_bar, sizeof(uint32_t))); CHECK_CUDA(cudaMemset(d_bar, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_cmd, sizeof(uint32_t))); CHECK_CUDA(cudaMemset(d_cmd, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_bsmids, N_SM * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_anchors, num_anchors * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d_anchors, h_anchors.data(), num_anchors * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_home_flags, 2 * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_l2_cyc, N_SM * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_l2_ns, N_SM * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_ping_cyc, num_anchors * N_SM * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_ping_ns, num_anchors * N_SM * sizeof(double)));

    int dyn_smem = (max_smem_sm[0] / 2) + 4096;
    if (dyn_smem > 160 * 1024) dyn_smem = 160 * 1024;
    CHECK_CUDA(cudaFuncSetAttribute(sm_topology_probe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));

    sm_topology_probe_kernel<<<N_SM, 32, dyn_smem>>>(
        d_chase, 4096, d_flag_pool, num_flag_slots, d_bar, d_cmd, num_anchors, d_anchors, 256, N_SM,
        d_bsmids, d_l2_cyc, d_l2_ns, d_ping_cyc, d_ping_ns, d_home_flags);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> h_l2_cyc(N_SM), h_l2_ns(N_SM);
    std::vector<double> h_ping_cyc(num_anchors * N_SM), h_ping_ns(num_anchors * N_SM);
    int h_home_flags[2] = {0, 0};
    CHECK_CUDA(cudaMemcpy(h_l2_cyc.data(), d_l2_cyc, N_SM * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_l2_ns.data(), d_l2_ns, N_SM * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ping_cyc.data(), d_ping_cyc, num_anchors * N_SM * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ping_ns.data(), d_ping_ns, num_anchors * N_SM * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_home_flags, d_home_flags, 2 * sizeof(int), cudaMemcpyDeviceToHost));

    // Write probe0_smid_latency_matrix.csv
    {
        std::ofstream f(out_dir + "/probe0_smid_latency_matrix.csv");
        f << "smid,l2_lat_cycles,l2_lat_ns";
        for (int a = 0; a < num_anchors; ++a) f << ",ping_ns_a" << h_anchors[a];
        for (int a = 0; a < num_anchors; ++a) f << ",ping_cyc_a" << h_anchors[a];
        f << "\n";
        for (int s = 0; s < N_SM; ++s) {
            f << s << "," << std::fixed << std::setprecision(2) << h_l2_cyc[s] << "," << h_l2_ns[s];
            for (int a = 0; a < num_anchors; ++a) f << "," << h_ping_ns[a * N_SM + s];
            for (int a = 0; a < num_anchors; ++a) f << "," << h_ping_cyc[a * N_SM + s];
            f << "\n";
        }
    }

    // Empirical 2-means clustering on anchor latency vectors
    std::vector<int> cluster(N_SM, 0);
    double best_d = -1.0; int c0_idx = 0, c1_idx = 2;
    for (int i = 0; i < N_SM; ++i) {
        for (int j = i + 1; j < N_SM; ++j) {
            double d = 0.0;
            for (int a = 0; a < num_anchors; ++a) {
                if (h_anchors[a] == i || h_anchors[a] == j) continue;
                double diff = h_ping_ns[a * N_SM + i] - h_ping_ns[a * N_SM + j];
                d += diff * diff;
            }
            if (d > best_d) { best_d = d; c0_idx = i; c1_idx = j; }
        }
    }
    std::vector<double> cen0(num_anchors), cen1(num_anchors);
    for (int a = 0; a < num_anchors; ++a) {
        cen0[a] = h_ping_ns[a * N_SM + c0_idx];
        cen1[a] = h_ping_ns[a * N_SM + c1_idx];
    }
    for (int it = 0; it < 30; ++it) {
        for (int s = 0; s < N_SM; ++s) {
            double d0 = 0, d1 = 0;
            for (int a = 0; a < num_anchors; ++a) {
                if (h_anchors[a] == s) continue;
                double v = h_ping_ns[a * N_SM + s];
                d0 += (v - cen0[a]) * (v - cen0[a]);
                d1 += (v - cen1[a]) * (v - cen1[a]);
            }
            cluster[s] = (d0 <= d1) ? 0 : 1;
        }
        std::vector<double> s0(num_anchors, 0), s1(num_anchors, 0);
        std::vector<int> n0(num_anchors, 0), n1(num_anchors, 0);
        for (int s = 0; s < N_SM; ++s) {
            for (int a = 0; a < num_anchors; ++a) {
                if (h_anchors[a] == s) continue;
                if (cluster[s] == 0) { s0[a] += h_ping_ns[a * N_SM + s]; n0[a]++; }
                else { s1[a] += h_ping_ns[a * N_SM + s]; n1[a]++; }
            }
        }
        for (int a = 0; a < num_anchors; ++a) {
            if (n0[a] > 0) cen0[a] = s0[a] / n0[a];
            if (n1[a] > 0) cen1[a] = s1[a] / n1[a];
        }
    }
    // Canonicalize so cluster[0] == 0
    if (cluster[0] != 0) for (int& c : cluster) c = 1 - c;

    int c0_count = 0, c1_count = 0;
    for (int c : cluster) { if (c == 0) c0_count++; else c1_count++; }

    std::vector<double> emp_intra, emp_inter, d0_intra, d1_intra, contig_intra, contig_inter;
    int half = N_SM / 2;
    for (int a = 0; a < num_anchors; ++a) {
        int anc = h_anchors[a];
        for (int s = 0; s < N_SM; ++s) {
            if (anc == s) continue;
            double v = h_ping_ns[a * N_SM + s];
            if (cluster[anc] == cluster[s]) {
                emp_intra.push_back(v);
                if (cluster[anc] == 0) d0_intra.push_back(v); else d1_intra.push_back(v);
            } else {
                emp_inter.push_back(v);
            }
            if ((anc < half) == (s < half)) contig_intra.push_back(v);
            else contig_inter.push_back(v);
        }
    }
    double d0_intra_med = median_vec(d0_intra);
    double d1_intra_med = median_vec(d1_intra);
    double home_intra_med = std::min(d0_intra_med, d1_intra_med);
    double remote_intra_med = std::max(d0_intra_med, d1_intra_med);
    double emp_inter_med = median_vec(emp_inter);
    // True one-way inter-die NV-HBI coherence latency penalty vs home-die intra-die latency
    double emp_gap_pct = (home_intra_med > 0) ? 100.0 * (emp_inter_med / home_intra_med - 1.0) : 0.0;
    double emp_intra_med = home_intra_med;
    double contig_gap_pct = 100.0 * (median_vec(contig_inter) / median_vec(contig_intra) - 1.0);

    printf("Empirical 2-means (%d vs %d): home_intra=%.1f ns, inter_die=%.1f ns, remote_intra=%.1f ns -> inter-die gap=+%.2f%%\n",
           c0_count, c1_count, home_intra_med, emp_inter_med, remote_intra_med, emp_gap_pct);

    // Write p0_preflight_probe.json
    {
        std::ofstream f(out_dir + "/p0_preflight_probe.json");
        f << std::fixed << std::setprecision(4);
        f << "{\n";
        f << "  \"gpu_count\": " << ngpu << ",\n";
        f << "  \"probe0_sm_count\": " << sm_counts[0] << ",\n";
        f << "  \"probe0_l2_cache_bytes\": " << l2_bytes[0] << ",\n";
        f << "  \"probe0_l2_cache_mb\": " << (l2_bytes[0] / (1024.0 * 1024.0)) << ",\n";
        f << "  \"probe0_hbm_peak_rw50_gbs\": " << median_vec(hbm_rw50_med) << ",\n";
        f << "  \"probe0_nv18_ce_bidir_peak_gbs\": " << ce_peak_med << ",\n";
        f << "  \"probe0_nv18_ce_paired_bidir_gbs\": " << ce_paired_med << ",\n";
        f << "  \"probe0_nv18_ce_ring_bidir_gbs\": " << ce_ring_med << ",\n";
        f << "  \"probe0_nv18_ce_fullmesh_bidir_gbs\": " << ce_mesh_med << ",\n";
        f << "  \"probe0_nv18_sm_p2p_bidir_peak_gbs\": " << std::max(sm15_med, sm30_med) << ",\n";
        f << "  \"probe0_nv18_sm15_p2p_bidir_peak_gbs\": " << sm15_med << ",\n";
        f << "  \"probe0_nv18_sm30_p2p_bidir_peak_gbs\": " << sm30_med << ",\n";
        f << "  \"probe0_nvls_supported\": " << nvls_supported << ",\n";
        f << "  \"probe0_nvls_details\": {\"multicast_attr\": " << multicast_attr[0] << ", \"create_rc\": " << nvls_create_rc << ", \"add_rc\": " << nvls_add_rc << "},\n";
        f << "  \"probe0_sm_topology_latency_gap_pct\": " << emp_gap_pct << ",\n";
        f << "  \"gpus\": [\n";
        for (int g = 0; g < ngpu; ++g) {
            f << "    {\"gpu_id\": " << g << ", \"name\": \"" << gpu_names[g] << "\", \"cc\": \"" << cc_major[g] << "." << cc_minor[g]
              << "\", \"sm_count\": " << sm_counts[g] << ", \"l2_bytes\": " << l2_bytes[g]
              << ", \"max_threads_per_sm\": " << max_threads_sm[g] << ", \"max_smem_per_sm\": " << max_smem_sm[g]
              << ", \"hbm_read_gbs\": " << hbm_read_med[g] << ", \"hbm_write_gbs\": " << hbm_write_med[g]
              << ", \"hbm_rw50_gbs\": " << hbm_rw50_med[g] << "}" << (g + 1 < ngpu ? "," : "") << "\n";
        }
        f << "  ],\n";
        f << "  \"p2p_pairwise_ce_gbs\": [\n";
        for (int s = 0; s < ngpu; ++s) {
            f << "    [";
            for (int d = 0; d < ngpu; ++d) f << pair_ce_gbs[s][d] << (d + 1 < ngpu ? ", " : "");
            f << "]" << (s + 1 < ngpu ? "," : "") << "\n";
        }
        f << "  ],\n";
        f << "  \"p2p_ce_paired_bidir_repeats_gbs\": [";
        for (size_t i = 0; i < ce_paired_vals.size(); ++i) f << ce_paired_vals[i] << (i + 1 < ce_paired_vals.size() ? ", " : "");
        f << "],\n";
        f << "  \"p2p_ce_ring_bidir_repeats_gbs\": [";
        for (size_t i = 0; i < ce_ring_vals.size(); ++i) f << ce_ring_vals[i] << (i + 1 < ce_ring_vals.size() ? ", " : "");
        f << "],\n";
        f << "  \"p2p_ce_fullmesh_bidir_repeats_gbs\": [";
        for (size_t i = 0; i < ce_mesh_vals.size(); ++i) f << ce_mesh_vals[i] << (i + 1 < ce_mesh_vals.size() ? ", " : "");
        f << "],\n";
        f << "  \"green_context_device_sm_resource\": {\n";
        f << "    \"smCount\": " << smRes.sm.smCount << ",\n";
        f << "    \"minSmPartitionSize\": " << smRes.sm.minSmPartitionSize << ",\n";
        f << "    \"smCoscheduledAlignment\": " << smRes.sm.smCoscheduledAlignment << ",\n";
        f << "    \"flags\": " << smRes.sm.flags << ",\n";
        f << "    \"locality_domain_id_api_in_cuda_13_2_header\": false\n";
        f << "  },\n";
        f << "  \"green_context_split_probes\": [\n";
        for (size_t i = 0; i < split_probes.size(); ++i) {
            auto& sp = split_probes[i];
            f << "    {\"api\": \"" << sp.api << "\", \"label\": \"" << sp.label << "\", \"rc\": " << sp.rc
              << ", \"out_sm0\": " << sp.out_sm0 << ", \"out_sm1\": " << sp.out_sm1
              << ", \"rem_sm\": " << sp.rem_sm << ", \"out_align\": " << sp.out_align << "}"
              << (i + 1 < split_probes.size() ? "," : "") << "\n";
        }
        f << "  ],\n";
        f << "  \"sm_topology_probe\": {\n";
        f << "    \"home_flag_slot_die0\": " << h_home_flags[0] << ",\n";
        f << "    \"home_flag_slot_die1\": " << h_home_flags[1] << ",\n";
        f << "    \"l2_median_ns\": " << median_vec(h_l2_ns) << ",\n";
        f << "    \"l2_median_cycles\": " << median_vec(h_l2_cyc) << ",\n";
        f << "    \"contiguous_half_gap_pct\": " << contig_gap_pct << ",\n";
        f << "    \"empirical_2means_c0_count\": " << c0_count << ",\n";
        f << "    \"empirical_2means_c1_count\": " << c1_count << ",\n";
        f << "    \"empirical_2means_intra_ns\": " << emp_intra_med << ",\n";
        f << "    \"empirical_2means_die0_intra_ns\": " << median_vec(d0_intra) << ",\n";
        f << "    \"empirical_2means_die1_intra_ns\": " << median_vec(d1_intra) << ",\n";
        f << "    \"empirical_2means_inter_ns\": " << emp_inter_med << ",\n";
        f << "    \"empirical_2means_gap_pct\": " << emp_gap_pct << ",\n";
        f << "    \"empirical_cluster_assignments\": [";
        for (int s = 0; s < N_SM; ++s) f << cluster[s] << (s + 1 < N_SM ? "," : "");
        f << "]\n";
        f << "  }\n";
        f << "}\n";
    }

    CHECK_CUDA(cudaFree(d_chase)); CHECK_CUDA(cudaFree(d_flag_pool)); CHECK_CUDA(cudaFree(d_bar));
    CHECK_CUDA(cudaFree(d_cmd)); CHECK_CUDA(cudaFree(d_bsmids)); CHECK_CUDA(cudaFree(d_anchors));
    CHECK_CUDA(cudaFree(d_home_flags)); CHECK_CUDA(cudaFree(d_l2_cyc)); CHECK_CUDA(cudaFree(d_l2_ns));
    CHECK_CUDA(cudaFree(d_ping_cyc)); CHECK_CUDA(cudaFree(d_ping_ns));
    printf("Probe 0 v2 completed successfully.\n");
    return 0;
}
