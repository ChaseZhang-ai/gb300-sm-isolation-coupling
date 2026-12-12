#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include "nvml_sampler.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <set>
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

#define CHECK_CUBLAS(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLASLt error %s:%d: %d\n", __FILE__, __LINE__, (int)st); \
        exit(1); \
    } \
} while(0)

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}

// Records every hardware %smid reachable inside a Green Context (1 CTA/SM via dynamic smem + spin delay)
__global__ void record_smids_kernel(uint32_t* __restrict__ smid_bitmap, int spin_cycles) {
    if (threadIdx.x == 0) {
        uint32_t sm = get_smid();
        atomicOr(&smid_bitmap[sm / 32], 1U << (sm % 32));
        uint64_t c0 = clock64();
        while ((clock64() - c0) < (uint64_t)spin_cycles) {}
    }
}

// W_uniform: wave-exact uniform SM-scaling compute + L2 microbenchmark (grid = 8 * S_comp CTAs)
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

// SM-P2P communication kernel running in the complementary Green Context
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
    std::string name;
    std::string subtest; // "3A" or "3B"
    int req_s_comp;
    int req_s_comm;
    int actual_s_comp = 0;
    int actual_s_comm = 0;
    bool valid = false;
    int create_rc = 0;
    CUgreenCtx gctx_comp[4] = {};
    CUgreenCtx gctx_comm[4] = {};
    CUstream stream_comp[4] = {};
    CUstream stream_comm[4] = {};
    std::vector<int> smids_comp_gpu0;
    std::vector<int> smids_comm_gpu0;
};

static std::vector<int> probe_stream_smids(CUstream st, int max_smem_sm) {
    uint32_t* d_bm = nullptr;
    CHECK_CUDA(cudaMalloc(&d_bm, 8 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_bm, 0, 8 * sizeof(uint32_t)));
    int dyn_smem = (max_smem_sm / 2) + 4096;
    if (dyn_smem > 160 * 1024) dyn_smem = 160 * 1024;
    CHECK_CUDA(cudaFuncSetAttribute(record_smids_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
    // Run 3 waves of 256 blocks with 200k-cycle spin so all assigned SMs fire
    for (int w = 0; w < 3; ++w) {
        record_smids_kernel<<<256, 32, dyn_smem, (cudaStream_t)st>>>(d_bm, 200000);
    }
    CHECK_CU(cuStreamSynchronize(st));
    uint32_t h_bm[8] = {};
    CHECK_CUDA(cudaMemcpy(h_bm, d_bm, 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_bm));
    std::vector<int> out;
    for (int s = 0; s < 256; ++s) {
        if (h_bm[s / 32] & (1U << (s % 32))) out.push_back(s);
    }
    return out;
}

static bool make_gctx_from_res(CUdevice dev, const CUdevResource& res, CUgreenCtx* gctx, CUstream* st) {
    CUdevResourceDesc desc = nullptr;
    CUresult r = cuDevResourceGenerateDesc(&desc, (CUdevResource*)&res, 1);
    if (r != CUDA_SUCCESS) return false;
    r = cuGreenCtxCreate(gctx, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
    if (r != CUDA_SUCCESS) return false;
    r = cuGreenCtxStreamCreate(st, *gctx, CU_STREAM_NON_BLOCKING, 0);
    return (r == CUDA_SUCCESS);
}

struct GemmAlgoInfo {
    bool found = false;
    cublasLtMatmulAlgo_t algo;
    int algo_id = -1;
    int tile_id = -1;
    int stages_id = -1;
    int cluster_shape_id = -1;
    int splitk = -1;
    size_t workspace_size = 0;
};

static GemmAlgoInfo select_cublaslt_algo(
    cublasLtHandle_t lt,
    cublasLtMatmulDesc_t opDesc,
    cublasLtMatrixLayout_t aDesc,
    cublasLtMatrixLayout_t bDesc,
    cublasLtMatrixLayout_t cDesc,
    int target_cluster_id,
    size_t max_ws)
{
    GemmAlgoInfo best;
    cublasLtMatmulPreference_t pref;
    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
    CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));

    const int max_heur = 128;
    std::vector<cublasLtMatmulHeuristicResult_t> heur(max_heur);
    int n_ret = 0;
    CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, max_heur, heur.data(), &n_ret));

    for (int i = 0; i < n_ret; ++i) {
        if (heur[i].state != CUBLAS_STATUS_SUCCESS) continue;
        int cs = 0, sk = 1, aid = -1, tid = -1, sid = -1;
        size_t sz = 0;
        cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cs, sizeof(cs), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tid, sizeof(tid), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &sid, sizeof(sid), &sz);
        bool match = (target_cluster_id == CUBLASLT_CLUSTER_SHAPE_1x1x1)
            ? (cs == CUBLASLT_CLUSTER_SHAPE_1x1x1)
            : (cs == CUBLASLT_CLUSTER_SHAPE_2x1x1 || cs == CUBLASLT_CLUSTER_SHAPE_1x2x1 || cs == CUBLASLT_CLUSTER_SHAPE_2x2x1);
        if (match && sk <= 1) {
            best.found = true;
            best.algo = heur[i].algo;
            best.algo_id = aid;
            best.tile_id = tid;
            best.stages_id = sid;
            best.cluster_shape_id = cs;
            best.splitk = sk;
            best.workspace_size = heur[i].workspaceSize;
            break;
        }
    }

    // Fallback: explicitly set cluster shape attribute on top heuristic algo if not found in list
    if (!best.found && n_ret > 0) {
        for (int i = 0; i < n_ret; ++i) {
            cublasLtMatmulAlgo_t cand = heur[i].algo;
            int cs_set = target_cluster_id;
            int sk_set = 1;
            cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cs_set, sizeof(cs_set));
            cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk_set, sizeof(sk_set));
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(lt, opDesc, aDesc, bDesc, cDesc, cDesc, &cand, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= max_ws) {
                int cs = 0, sk = 1, aid = -1, tid = -1, sid = -1; size_t sz = 0;
                cublasLtMatmulAlgoConfigGetAttribute(&cand, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cs, sizeof(cs), &sz);
                cublasLtMatmulAlgoConfigGetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);
                cublasLtMatmulAlgoConfigGetAttribute(&cand, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), &sz);
                cublasLtMatmulAlgoConfigGetAttribute(&cand, CUBLASLT_ALGO_CONFIG_TILE_ID, &tid, sizeof(tid), &sz);
                cublasLtMatmulAlgoConfigGetAttribute(&cand, CUBLASLT_ALGO_CONFIG_STAGES_ID, &sid, sizeof(sid), &sz);
                best.found = true;
                best.algo = cand;
                best.algo_id = aid;
                best.tile_id = tid;
                best.stages_id = sid;
                best.cluster_shape_id = cs;
                best.splitk = sk;
                best.workspace_size = chk.workspaceSize;
                break;
            }
        }
    }

    CHECK_CUBLAS(cublasLtMatmulPreferenceDestroy(pref));
    return best;
}

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : "artifacts";
    CHECK_CU(cuInit(0));
    const int ngpu = 4;
    int sm_count = 152, max_smem_sm = 233472;
    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        for (int p = 0; p < ngpu; ++p) if (p != g) {
            cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CHECK_CUDA(e);
            cudaGetLastError();
        }
    }
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
    CHECK_CUDA(cudaDeviceGetAttribute(&max_smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));

    // Read Probe 0 empirical die cluster assignments if available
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
            for (char ch : arr) {
                if ((ch == '0' || ch == '1') && idx < sm_count) die_cluster[idx++] = ch - '0';
            }
        }
    }

    // Build all Green Context configs (3A + 3B) across all 4 GPUs
    std::vector<GcConfig> configs;
    auto add_3a = [&](const std::string& name, int sc, int sm, bool use_split_cs2) {
        GcConfig cfg;
        cfg.name = name;
        cfg.subtest = "3A";
        cfg.req_s_comp = sc;
        cfg.req_s_comm = sm;
        cfg.valid = true;
        for (int g = 0; g < ngpu; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CUdevice dev; CHECK_CU(cuDeviceGet(&dev, g));
            CUdevResource smRes; memset(&smRes, 0, sizeof(smRes));
            CHECK_CU(cuDeviceGetDevResource(dev, &smRes, CU_DEV_RESOURCE_TYPE_SM));
            if (sm == 0) {
                // 152+0 full device
                cfg.actual_s_comp = smRes.sm.smCount;
                cfg.actual_s_comm = 0;
                CHECK_CU(cuStreamCreate(&cfg.stream_comp[g], CU_STREAM_NON_BLOCKING));
                cfg.stream_comm[g] = nullptr;
            } else if (use_split_cs2) {
                CUdevResource res[2], rem; memset(res, 0, sizeof(res)); memset(&rem, 0, sizeof(rem));
                CU_DEV_SM_RESOURCE_GROUP_PARAMS gp[2]; memset(gp, 0, sizeof(gp));
                gp[0].smCount = sc; gp[0].coscheduledSmCount = 2;
                gp[1].smCount = sm; gp[1].coscheduledSmCount = 2;
                CUresult r = cuDevSmResourceSplit(res, 2, &smRes, &rem, 0, gp);
                if (r != CUDA_SUCCESS) { cfg.valid = false; cfg.create_rc = (int)r; break; }
                cfg.actual_s_comp = res[0].sm.smCount;
                cfg.actual_s_comm = res[1].sm.smCount;
                if (!make_gctx_from_res(dev, res[0], &cfg.gctx_comp[g], &cfg.stream_comp[g]) ||
                    !make_gctx_from_res(dev, res[1], &cfg.gctx_comm[g], &cfg.stream_comm[g])) {
                    cfg.valid = false; cfg.create_rc = -1; break;
                }
            } else {
                CUdevResource rcomp, rcomm; memset(&rcomp, 0, sizeof(rcomp)); memset(&rcomm, 0, sizeof(rcomm));
                unsigned int nb = 1;
                CUresult r = cuDevSmResourceSplitByCount(&rcomp, &nb, &smRes, &rcomm, 0, sc);
                if (r != CUDA_SUCCESS) { cfg.valid = false; cfg.create_rc = (int)r; break; }
                cfg.actual_s_comp = rcomp.sm.smCount;
                cfg.actual_s_comm = rcomm.sm.smCount;
                if (!make_gctx_from_res(dev, rcomp, &cfg.gctx_comp[g], &cfg.stream_comp[g]) ||
                    !make_gctx_from_res(dev, rcomm, &cfg.gctx_comm[g], &cfg.stream_comm[g])) {
                    cfg.valid = false; cfg.create_rc = -1; break;
                }
            }
        }
        if (cfg.valid) {
            CHECK_CUDA(cudaSetDevice(0));
            cfg.smids_comp_gpu0 = probe_stream_smids(cfg.stream_comp[0], max_smem_sm);
            if (cfg.stream_comm[0]) cfg.smids_comm_gpu0 = probe_stream_smids(cfg.stream_comm[0], max_smem_sm);
            printf("GC %-22s: valid=1 comp=%d (recorded %zu smids) comm=%d (recorded %zu smids)\n",
                   cfg.name.c_str(), cfg.actual_s_comp, cfg.smids_comp_gpu0.size(),
                   cfg.actual_s_comm, cfg.smids_comm_gpu0.size());
        } else {
            printf("GC %-22s: FAILED rc=%d\n", cfg.name.c_str(), cfg.create_rc);
        }
        configs.push_back(cfg);
    };

    add_3a("152+0", 152, 0, false);
    add_3a("144+8", 144, 8, false);
    add_3a("136+16", 136, 16, false);
    add_3a("128+24", 128, 24, false);
    add_3a("120+32", 120, 32, false);
    add_3a("80+72", 80, 72, false);
    add_3a("76+76", 76, 76, true);

    // Sub-test 3B: Equal-SM Physical Placements (S_comp = 72 SMs, S_comm = 16 SMs from disjoint region)
    auto add_3b = [&](const std::string& name, int place_type) {
        GcConfig cfg;
        cfg.name = name;
        cfg.subtest = "3B";
        cfg.req_s_comp = 72;
        cfg.req_s_comm = 16;
        cfg.valid = true;
        for (int g = 0; g < ngpu; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CUdevice dev; CHECK_CU(cuDeviceGet(&dev, g));
            CUdevResource smRes; memset(&smRes, 0, sizeof(smRes));
            CHECK_CU(cuDeviceGetDevResource(dev, &smRes, CU_DEV_RESOURCE_TYPE_SM));
            CUdevResource rcomp{}, rcomm{}, tmp1{}, tmp2{};
            unsigned int nb = 1;
            CUresult r = CUDA_SUCCESS;
            if (place_type == 0) {
                // Placement_Low: first 72 SMs; comm = first 16 of remaining 80
                r = cuDevSmResourceSplitByCount(&rcomp, &nb, &smRes, &tmp1, 0, 72);
                if (r == CUDA_SUCCESS) { nb = 1; r = cuDevSmResourceSplitByCount(&rcomm, &nb, &tmp1, &tmp2, 0, 16); }
            } else if (place_type == 1) {
                // Placement_High: split off 80 from bottom -> remainder is upper 72 SMs; comm = first 16 of bottom 80
                r = cuDevSmResourceSplitByCount(&tmp1, &nb, &smRes, &rcomp, 0, 80);
                if (r == CUDA_SUCCESS) { nb = 1; r = cuDevSmResourceSplitByCount(&rcomm, &nb, &tmp1, &tmp2, 0, 16); }
            } else {
                // Placement_Mid_CrossDie: split off 40 from bottom -> split 72 from remaining 112; comm = first 16 of bottom 40
                r = cuDevSmResourceSplitByCount(&tmp1, &nb, &smRes, &tmp2, 0, 40);
                if (r == CUDA_SUCCESS) { nb = 1; r = cuDevSmResourceSplitByCount(&rcomp, &nb, &tmp2, nullptr, 0, 72); }
                if (r == CUDA_SUCCESS) { nb = 1; r = cuDevSmResourceSplitByCount(&rcomm, &nb, &tmp1, nullptr, 0, 16); }
            }
            if (r != CUDA_SUCCESS) { cfg.valid = false; cfg.create_rc = (int)r; break; }
            cfg.actual_s_comp = rcomp.sm.smCount;
            cfg.actual_s_comm = rcomm.sm.smCount;
            if (!make_gctx_from_res(dev, rcomp, &cfg.gctx_comp[g], &cfg.stream_comp[g]) ||
                !make_gctx_from_res(dev, rcomm, &cfg.gctx_comm[g], &cfg.stream_comm[g])) {
                cfg.valid = false; cfg.create_rc = -1; break;
            }
        }
        if (cfg.valid) {
            CHECK_CUDA(cudaSetDevice(0));
            cfg.smids_comp_gpu0 = probe_stream_smids(cfg.stream_comp[0], max_smem_sm);
            cfg.smids_comm_gpu0 = probe_stream_smids(cfg.stream_comm[0], max_smem_sm);
            int d0 = 0, d1 = 0;
            for (int sm : cfg.smids_comp_gpu0) { if (sm < sm_count) { if (die_cluster[sm] == 0) d0++; else d1++; } }
            printf("GC %-22s: valid=1 comp=%d (smids=%zu, die0=%d, die1=%d) comm=%d\n",
                   cfg.name.c_str(), cfg.actual_s_comp, cfg.smids_comp_gpu0.size(), d0, d1, cfg.actual_s_comm);
        } else {
            printf("GC %-22s: FAILED rc=%d\n", cfg.name.c_str(), cfg.create_rc);
        }
        configs.push_back(cfg);
    };

    add_3b("Placement_Low", 0);
    add_3b("Placement_High", 1);
    add_3b("Placement_Mid_CrossDie", 2);

    // Save ch3_smid_assignments.json immediately
    {
        std::ofstream f(out_dir + "/ch3_smid_assignments.json");
        f << "{\n  \"sm_count\": " << sm_count << ",\n  \"green_contexts\": [\n";
        for (size_t i = 0; i < configs.size(); ++i) {
            const auto& c = configs[i];
            int d0 = 0, d1 = 0;
            for (int sm : c.smids_comp_gpu0) if (sm < sm_count) { if (die_cluster[sm] == 0) d0++; else d1++; }
            int cd0 = 0, cd1 = 0;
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

    // Setup cuBLASLt BF16 GEMM at wave-exact shape M=6144, N=6144, K=4096
    // (2304 output tiles of 128x128: exact multiple of 64, 72, 128, 144 and their halves!)
    const int M = 6144, N = 6144, K = 4096;
    const size_t bytesA = (size_t)M * K * 2;
    const size_t bytesB = (size_t)K * N * 2;
    const size_t bytesC = (size_t)M * N * 2;
    const size_t ws_bytes = 64ULL * 1024 * 1024;
    const size_t unif_bytes = 32ULL * 1024 * 1024; // L2-resident 32MB buffer for W_uniform
    const size_t p2p_bytes = 64ULL * 1024 * 1024;

    cublasLtHandle_t lt[4];
    cublasLtMatmulDesc_t opDesc;
    cublasLtMatrixLayout_t aDesc, bDesc, cDesc;
    void *dA[4], *dB[4], *dC[4], *dWS[4], *dUnif[4], *dP2Psrc[4], *dP2Pdst[4];
    uint64_t *dSink[4];

    CHECK_CUBLAS(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, M, K));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, N, K));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, M, N, M));

    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUBLAS(cublasLtCreate(&lt[g]));
        CHECK_CUDA(cudaMalloc(&dA[g], bytesA)); CHECK_CUDA(cudaMemset(dA[g], 0x3c, bytesA));
        CHECK_CUDA(cudaMalloc(&dB[g], bytesB)); CHECK_CUDA(cudaMemset(dB[g], 0x3c, bytesB));
        CHECK_CUDA(cudaMalloc(&dC[g], bytesC)); CHECK_CUDA(cudaMemset(dC[g], 0x00, bytesC));
        CHECK_CUDA(cudaMalloc(&dWS[g], ws_bytes));
        CHECK_CUDA(cudaMalloc(&dUnif[g], unif_bytes)); CHECK_CUDA(cudaMemset(dUnif[g], 0x3c, unif_bytes));
        CHECK_CUDA(cudaMalloc(&dSink[g], 256 * sizeof(uint64_t)));
        CHECK_CUDA(cudaMalloc(&dP2Psrc[g], p2p_bytes)); CHECK_CUDA(cudaMemset(dP2Psrc[g], 0x22 + g, p2p_bytes));
        CHECK_CUDA(cudaMalloc(&dP2Pdst[g], p2p_bytes)); CHECK_CUDA(cudaMemset(dP2Pdst[g], 0x00, p2p_bytes));
    }

    CHECK_CUDA(cudaSetDevice(0));
    GemmAlgoInfo algo_1cta = select_cublaslt_algo(lt[0], opDesc, aDesc, bDesc, cDesc, CUBLASLT_CLUSTER_SHAPE_1x1x1, ws_bytes);
    GemmAlgoInfo algo_2cta = select_cublaslt_algo(lt[0], opDesc, aDesc, bDesc, cDesc, CUBLASLT_CLUSTER_SHAPE_2x1x1, ws_bytes);
    printf("cuBLASLt W_1cta: found=%d algoId=%d tileId=%d stagesId=%d clusterId=%d splitK=%d\n",
           algo_1cta.found, algo_1cta.algo_id, algo_1cta.tile_id, algo_1cta.stages_id, algo_1cta.cluster_shape_id, algo_1cta.splitk);
    printf("cuBLASLt W_2cta: found=%d algoId=%d tileId=%d stagesId=%d clusterId=%d splitK=%d\n",
           algo_2cta.found, algo_2cta.algo_id, algo_2cta.tile_id, algo_2cta.stages_id, algo_2cta.cluster_shape_id, algo_2cta.splitk);

    // Calibrate iteration counts for >= 0.50 s on full 152 SMs
    float alpha = 1.0f, beta = 0.0f;
    cudaEvent_t ev0[4], ev1[4];
    for (int g = 0; g < ngpu; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaEventCreate(&ev0[g]));
        CHECK_CUDA(cudaEventCreate(&ev1[g]));
    }

    auto cal_gemm_iters = [&](const GemmAlgoInfo& ai) -> int {
        if (!ai.found) return 10;
        CHECK_CUDA(cudaSetDevice(0));
        for (int w = 0; w < 5; ++w)
            cublasLtMatmul(lt[0], opDesc, &alpha, dA[0], aDesc, dB[0], bDesc, &beta, dC[0], cDesc, dC[0], cDesc, &ai.algo, dWS[0], ws_bytes, (cudaStream_t)configs[0].stream_comp[0]);
        CHECK_CU(cuStreamSynchronize(configs[0].stream_comp[0]));
        CHECK_CUDA(cudaEventRecord(ev0[0], (cudaStream_t)configs[0].stream_comp[0]));
        for (int w = 0; w < 50; ++w)
            cublasLtMatmul(lt[0], opDesc, &alpha, dA[0], aDesc, dB[0], bDesc, &beta, dC[0], cDesc, dC[0], cDesc, &ai.algo, dWS[0], ws_bytes, (cudaStream_t)configs[0].stream_comp[0]);
        CHECK_CUDA(cudaEventRecord(ev1[0], (cudaStream_t)configs[0].stream_comp[0]));
        CHECK_CUDA(cudaEventSynchronize(ev1[0]));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[0], ev1[0]));
        double sec_per = (ms * 1e-3) / 50.0;
        int it = std::max(50, (int)std::ceil(0.52 / sec_per));
        printf("  Calibrated GEMM cluster=%d: %.3f ms/iter (%.1f TFLOPS), iters=%d\n",
               ai.cluster_shape_id, sec_per * 1e3, (2.0 * M * N * K) / sec_per / 1e12, it);
        return it;
    };
    int iters_1cta = cal_gemm_iters(algo_1cta);
    int iters_2cta = cal_gemm_iters(algo_2cta);

    // Calibrate W_uniform work_iters for >= 0.52 s on 152 SMs
    int unif_work_iters = 4000;
    {
        CHECK_CUDA(cudaSetDevice(0));
        size_t nv4 = unif_bytes / sizeof(uint4);
        uniform_sm_kernel<<<8 * sm_count, 256, 0, (cudaStream_t)configs[0].stream_comp[0]>>>((uint4*)dUnif[0], nv4, 200, dSink[0]);
        CHECK_CU(cuStreamSynchronize(configs[0].stream_comp[0]));
        CHECK_CUDA(cudaEventRecord(ev0[0], (cudaStream_t)configs[0].stream_comp[0]));
        uniform_sm_kernel<<<8 * sm_count, 256, 0, (cudaStream_t)configs[0].stream_comp[0]>>>((uint4*)dUnif[0], nv4, 1000, dSink[0]);
        CHECK_CUDA(cudaEventRecord(ev1[0], (cudaStream_t)configs[0].stream_comp[0]));
        CHECK_CUDA(cudaEventSynchronize(ev1[0]));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[0], ev1[0]));
        unif_work_iters = std::max(1000, (int)std::ceil(1000.0 * (0.52 / (ms * 1e-3))));
        printf("  Calibrated W_uniform: 1000 work_iters = %.1f ms -> using work_iters=%d\n", ms, unif_work_iters);
    }

    NvmlSampler nvml(ngpu, 10);
    nvml.start();

    struct Ch3Cond {
        int cfg_idx;
        std::string workload; // "W_uniform", "W_1cta", "W_2cta"
        bool overlapped;
    };
    std::vector<Ch3Cond> conds;
    for (size_t i = 0; i < configs.size(); ++i) {
        if (!configs[i].valid) continue;
        for (const std::string& wl : {"W_uniform", "W_1cta", "W_2cta"}) {
            conds.push_back({(int)i, wl, false});
            if (configs[i].actual_s_comm > 0) {
                conds.push_back({(int)i, wl, true});
            }
        }
    }

    struct Ch3Record {
        int seed;
        std::string config_name;
        std::string subtest;
        std::string workload;
        bool overlapped;
        int s_comp;
        int s_comm;
        int launch_rc;
        double elapsed_s[4];
        double throughput[4]; // TFLOPS for GEMM, GCTA-iter/s for W_uniform
        double comm_bw_gbs[4];
        double sm_clock_mhz[4];
        double power_w[4];
    };
    std::vector<Ch3Record> records;

    const size_t unif_nv4 = unif_bytes / sizeof(uint4);
    const size_t p2p_nv4 = p2p_bytes / sizeof(uint4);

    for (int seed : {0, 1, 2, 3, 4}) {
        std::vector<int> order(conds.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(3000 + seed);
        std::shuffle(order.begin(), order.end(), rng);
        printf("=== Channel 3 Seed %d (%zu conditions) ===\n", seed, conds.size());
        fflush(stdout);

        for (int idx : order) {
            const auto& c = conds[idx];
            const auto& cfg = configs[c.cfg_idx];

            // Background SM-P2P comm threads in complementary Green Context
            std::atomic<bool> stop_comm{false};
            std::atomic<bool> in_win{false};
            std::atomic<uint64_t> comm_tx_bytes[4];
            for (int g = 0; g < ngpu; ++g) comm_tx_bytes[g].store(0);
            std::vector<std::thread> comm_threads;

            if (c.overlapped && cfg.actual_s_comm > 0) {
                for (int g = 0; g < ngpu; ++g) {
                    comm_threads.emplace_back([&, g]() {
                        CHECK_CUDA(cudaSetDevice(g));
                        int peer = g ^ 1; // paired bidirectional 0<->1, 2<->3
                        int comm_grid = std::max(1, cfg.actual_s_comm);
                        cudaStream_t st = (cudaStream_t)cfg.stream_comm[g];
                        while (!stop_comm.load(std::memory_order_relaxed)) {
                            sm_p2p_comm_kernel<<<comm_grid, 512, 0, st>>>((const uint4*)dP2Psrc[g], (uint4*)dP2Pdst[peer], p2p_nv4, 4);
                            cudaStreamSynchronize(st);
                            if (in_win.load(std::memory_order_relaxed)) {
                                comm_tx_bytes[g].fetch_add(4ULL * p2p_bytes, std::memory_order_relaxed);
                            }
                        }
                    });
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }

            // Scale iterations proportionally for smaller S_comp so runtime stays ~0.5s (not 1.5s)
            // Keep exact same total work across equal-SM 3B placements (all have S_comp=72)!
            int run_iters = 1;
            if (c.workload == "W_uniform") {
                run_iters = unif_work_iters;
            } else if (c.workload == "W_1cta") {
                run_iters = std::max(20, (int)std::round((double)iters_1cta * ((double)cfg.actual_s_comp / (double)sm_count)));
            } else {
                run_iters = std::max(20, (int)std::round((double)iters_2cta * ((double)cfg.actual_s_comp / (double)sm_count)));
            }

            // Warmup (10 iterations) & check launch validity
            int launch_rc = 0;
            for (int g = 0; g < ngpu; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                cudaStream_t st = (cudaStream_t)cfg.stream_comp[g];
                if (c.workload == "W_uniform") {
                    uniform_sm_kernel<<<8 * cfg.actual_s_comp, 256, 0, st>>>((uint4*)dUnif[g], unif_nv4, 100, dSink[g]);
                    cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess) launch_rc = (int)e;
                } else {
                    const auto& ai = (c.workload == "W_1cta") ? algo_1cta : algo_2cta;
                    if (!ai.found) { launch_rc = -1; }
                    else {
                        for (int w = 0; w < 10; ++w) {
                            cublasStatus_t st_b = cublasLtMatmul(lt[g], opDesc, &alpha, dA[g], aDesc, dB[g], bDesc, &beta, dC[g], cDesc, dC[g], cDesc, &ai.algo, dWS[g], ws_bytes, st);
                            if (st_b != CUBLAS_STATUS_SUCCESS) { launch_rc = (int)st_b; break; }
                        }
                    }
                }
            }
            if (launch_rc == 0) {
                for (int g = 0; g < ngpu; ++g) {
                    CHECK_CUDA(cudaSetDevice(g));
                    cudaError_t e = cudaStreamSynchronize((cudaStream_t)cfg.stream_comp[g]);
                    if (e != cudaSuccess) launch_rc = (int)e;
                }
            }

            Ch3Record rec{};
            rec.seed = seed;
            rec.config_name = cfg.name;
            rec.subtest = cfg.subtest;
            rec.workload = c.workload;
            rec.overlapped = c.overlapped;
            rec.s_comp = cfg.actual_s_comp;
            rec.s_comm = cfg.actual_s_comm;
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
                        // Wave-exact grid = 8 * S_comp CTAs -> total work scales with S_comp!
                        uniform_sm_kernel<<<8 * cfg.actual_s_comp, 256, 0, st>>>((uint4*)dUnif[g], unif_nv4, run_iters, dSink[g]);
                    } else {
                        const auto& ai = (c.workload == "W_1cta") ? algo_1cta : algo_2cta;
                        for (int it = 0; it < run_iters; ++it) {
                            cublasStatus_t st_b = cublasLtMatmul(lt[g], opDesc, &alpha, dA[g], aDesc, dB[g], bDesc, &beta, dC[g], cDesc, dC[g], cDesc, &ai.algo, dWS[g], ws_bytes, st);
                            if (st_b != CUBLAS_STATUS_SUCCESS) { rec.launch_rc = (int)st_b; break; }
                        }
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
                        // Throughput in CTA-work-units / s = (8 * S_comp * run_iters) / elapsed_s
                        rec.throughput[g] = (double)(8 * cfg.actual_s_comp) * (double)run_iters / rec.elapsed_s[g] / 1e6;
                    } else {
                        // GEMM TFLOPS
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
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
        }
    }

    // Write ch3_green_context.json
    {
        std::ofstream f(out_dir + "/ch3_green_context.json");
        f << std::fixed << std::setprecision(4);
        f << "{\n";
        f << "  \"gemm_shape\": {\"M\": " << M << ", \"N\": " << N << ", \"K\": " << K << ", \"tile_128x128_count\": " << ((M / 128) * (N / 128)) << "},\n";
        f << "  \"algo_1cta\": {\"found\": " << (algo_1cta.found ? "true" : "false") << ", \"algo_id\": " << algo_1cta.algo_id
          << ", \"tile_id\": " << algo_1cta.tile_id << ", \"stages_id\": " << algo_1cta.stages_id
          << ", \"cluster_shape_id\": " << algo_1cta.cluster_shape_id << ", \"splitk\": " << algo_1cta.splitk << "},\n";
        f << "  \"algo_2cta\": {\"found\": " << (algo_2cta.found ? "true" : "false") << ", \"algo_id\": " << algo_2cta.algo_id
          << ", \"tile_id\": " << algo_2cta.tile_id << ", \"stages_id\": " << algo_2cta.stages_id
          << ", \"cluster_shape_id\": " << algo_2cta.cluster_shape_id << ", \"splitk\": " << algo_2cta.splitk << "},\n";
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
        cublasLtDestroy(lt[g]);
        cudaFree(dA[g]); cudaFree(dB[g]); cudaFree(dC[g]); cudaFree(dWS[g]);
        cudaFree(dUnif[g]); cudaFree(dSink[g]); cudaFree(dP2Psrc[g]); cudaFree(dP2Pdst[g]);
        cudaEventDestroy(ev0[g]); cudaEventDestroy(ev1[g]);
    }
    printf("Channel 3 completed successfully (%zu trials).\n", records.size());
    return 0;
}
