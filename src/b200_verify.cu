// @name:  b200_verify
// @arch:  sm_100a
// @flags: -lcuda
// rev: 2 (includes .nv.merc.nv.info patching)
//
// b200_verify.cu — Single-shot B200 verification covering:
//   1. patch      : Causal in-place patching of EIATTR_VRC_CTA_INIT_COUNT (P0..P4e)
//                   with per-case fork()+timeout isolation for safety.
//   2. cta2       : cta_group::2 cluster probes + 1CTA<->2CTA shared VRC pool (X5-X7).
//   2x. cta2x     : (opt-in, not in `all`) X5-X7 rerun + reverse direction X8-X11.
//   3. hol        : Head-of-line blocking control (LATE vs SMEM_PLAIN, equal vs high priority).
//   4. perf_cliff : Unified device-span capacity cliff sweep (bps = 8,12,14,15,16,24)
//                   using exact spin_ns holds.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "../build/patched_cubins.h"

namespace fs = std::filesystem;

#define CUDA_CHECK(call)                                                \
do {                                                                    \
    cudaError_t err_ = (call);                                          \
    if (err_ != cudaSuccess) {                                          \
        fprintf(stderr, "CUDA Error at %s:%d: %s -> %s\n",              \
                __FILE__, __LINE__, #call, cudaGetErrorString(err_));   \
        std::fflush(stderr);                                            \
        _exit(2);                                                       \
    }                                                                   \
} while (0)

constexpr uint32_t kNoAddr = 0xFFFFFFFFu;

struct Rec {
    unsigned long long t_pre, t_alloc, t_del, t_rel, t_exit;
    uint32_t smid, addr;
};

// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ unsigned long long now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

__device__ __forceinline__ uint32_t get_cluster_ctarank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

__device__ __forceinline__ void hold_ns(unsigned long long ns) {
    const unsigned long long t0 = now();
    while (now() - t0 < ns) __nanosleep(256);
    __syncwarp();
}

__device__ __forceinline__ void spin_ns(unsigned long long ns) {
    const unsigned long long t0 = now();
    while (now() - t0 < ns) { }
    __syncwarp();
}

template <int NCOLS>
__device__ __forceinline__ void tmem_alloc_1cta(uint32_t smem_slot) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_slot), "r"(NCOLS) : "memory");
}

template <int NCOLS>
__device__ __forceinline__ void tmem_dealloc_1cta(uint32_t taddr) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(taddr), "r"(NCOLS) : "memory");
}

__device__ __forceinline__ void tmem_relinquish_1cta() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t read_tmem_base(const uint32_t* slot) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    return *slot;
}

// ---------------------------------------------------------------- run_dir helper
// Output directory: $OUT_DIR if set (created if missing), else the current directory.
static const fs::path& run_dir() {
    static const fs::path dir = [] {
        std::error_code ec;
        if (const char* d = std::getenv("OUT_DIR"); d && *d) { fs::create_directories(d, ec); return fs::path(d); }
        return fs::current_path(ec);
    }();
    return dir;
}

static std::string out_path(const char* name) {
    return (run_dir() / name).string();
}

static FILE* open_file(const char* path, const char* mode) {
    FILE* f = fopen(path, mode);
    if (!f) { perror(path); _exit(3); }
    return f;
}

// ---------------------------------------------------------------- stats helpers
static void overlap_stats(const std::vector<Rec>& v, long long& pairs, int& max_conc) {
    std::map<uint32_t, std::vector<const Rec*>> by_sm;
    for (const Rec& r : v) by_sm[r.smid].push_back(&r);
    pairs = 0;
    max_conc = 0;
    for (auto& [sm, list] : by_sm) {
        std::sort(list.begin(), list.end(),
                  [](const Rec* a, const Rec* b) { return a->t_pre < b->t_pre; });
        for (size_t i = 0; i < list.size(); ++i)
            for (size_t j = i + 1; j < list.size() && list[j]->t_pre < list[i]->t_exit; ++j)
                ++pairs;
        std::vector<std::pair<unsigned long long, int>> ev;
        for (const Rec* r : list) { ev.push_back({r->t_pre, +1}); ev.push_back({r->t_exit, -1}); }
        std::sort(ev.begin(), ev.end());
        int cur = 0;
        for (auto& e : ev) { cur += e.second; max_conc = std::max(max_conc, cur); }
    }
}

static double median(std::vector<double> x) {
    if (x.empty()) return 0.0;
    std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end());
    return x[x.size() / 2];
}

// Run a callable in a forked child with a hard wall-clock timeout (seconds).
// Parent must NOT have touched CUDA before calling this!
template <typename Fn>
static int run_isolated(const char* label, int timeout_sec, Fn&& fn) {
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); return -1; }
    if (pid == 0) {
        fn();
        std::fflush(stdout);
        std::fflush(stderr);
        _exit(0);
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    int status = 0;
    while (true) {
        pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) {
            if (WIFEXITED(status)) return WEXITSTATUS(status);
            if (WIFSIGNALED(status)) {
                fprintf(stderr, "[ISOLATED] %s killed by signal %d\n", label, WTERMSIG(status));
                return 128 + WTERMSIG(status);
            }
            return -1;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            fprintf(stderr, "[ISOLATED] %s TIMED OUT after %ds -> SIGKILL\n", label, timeout_sec);
            kill(pid, SIGKILL);
            waitpid(pid, &status, 0);
            return 124;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

// ============================================================================
// STAGE 1: Causal cubin patching (P0..P4e)
// ============================================================================
static void run_one_patched_case(const PatchedCase& tc, int bps, int hold_us, int reps,
                                 const std::string& csv_path,
                                 const std::string& trace_csv_path = "") {
    CUresult rc = cuInit(0);
    if (rc != CUDA_SUCCESS) { fprintf(stderr, "[%s] cuInit failed: %d\n", tc.id, int(rc)); _exit(10); }
    CUdevice dev;
    CUcontext ctx;
    if ((rc = cuDeviceGet(&dev, 0)) != CUDA_SUCCESS ||
        (rc = cuDevicePrimaryCtxRetain(&ctx, dev)) != CUDA_SUCCESS ||
        (rc = cuCtxSetCurrent(ctx)) != CUDA_SUCCESS) {
        fprintf(stderr, "[%s] primary ctx setup failed: %d\n", tc.id, int(rc)); _exit(11);
    }

    int num_sms = 0;
    cuDeviceGetAttribute(&num_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    const int grid = bps * num_sms;

    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    rc = cuModuleLoadData(&mod, tc.data);
    if (rc != CUDA_SUCCESS) {
        const char* s = nullptr; cuGetErrorName(rc, &s);
        printf("[PATCH] %-18s %-18s 0x%02x->0x%02x  LOAD_FAILED: %s (%d)\n",
               tc.id, tc.kernel, tc.old_vrc, tc.new_vrc, s ? s : "?", int(rc));
        FILE* f = open_file(csv_path.c_str(), "a");
        fprintf(f, "%s,%s,0x%02x,0x%02x,LOAD_FAILED_%s,-1,-1,-1,-1.0\n",
                tc.id, tc.kernel, tc.old_vrc, tc.new_vrc, s ? s : "ERR");
        fclose(f);
        cuDevicePrimaryCtxRelease(dev);
        return;
    }

    rc = cuModuleGetFunction(&fn, mod, tc.kernel);
    if (rc != CUDA_SUCCESS) {
        const char* s = nullptr; cuGetErrorName(rc, &s);
        printf("[PATCH] %-18s GET_FUNC_FAILED: %s\n", tc.id, s ? s : "?");
        cuModuleUnload(mod); cuCtxDestroy(ctx);
        return;
    }

    int occ = -1;
    CUresult occ_rc = cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 32, 0);
    if (occ_rc != CUDA_SUCCESS) {
        const char* s = nullptr; cuGetErrorName(occ_rc, &s);
        printf("[PATCH] %-18s OCC_API_FAILED: %s\n", tc.id, s ? s : "?");
    }

    CUdeviceptr d_rec = 0;
    cuMemAlloc(&d_rec, grid * sizeof(Rec));
    std::vector<Rec> h_rec(grid);

    for (int rep = -1; rep < reps; ++rep) {
        unsigned long long hold = (rep < 0) ? 10'000ull : 1000ull * hold_us;
        int arm = 0;  // SAFETY: never execute TMEM alloc/dealloc
        void* d_ptr = reinterpret_cast<void*>(d_rec);
        void* args[] = { &d_ptr, &hold, &arm };
        cuMemsetD8(d_rec, 0, grid * sizeof(Rec));
        CUresult lrc = cuLaunchKernel(fn, grid, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr);
        if (lrc != CUDA_SUCCESS) {
            const char* s = nullptr; cuGetErrorName(lrc, &s);
            printf("[PATCH] %-18s %-18s 0x%02x->0x%02x  occ=%2d  LAUNCH_FAILED: %s\n",
                   tc.id, tc.kernel, tc.old_vrc, tc.new_vrc, occ, s ? s : "?");
            FILE* f = open_file(csv_path.c_str(), "a");
            fprintf(f, "%s,%s,0x%02x,0x%02x,LAUNCH_FAILED_%s,%d,-1,-1,-1.0\n",
                    tc.id, tc.kernel, tc.old_vrc, tc.new_vrc, s ? s : "ERR", occ);
            fclose(f);
            cuMemFree(d_rec); cuModuleUnload(mod); cuCtxDestroy(ctx);
            return;
        }
        CUresult src = cuCtxSynchronize();
        if (src != CUDA_SUCCESS) {
            const char* s = nullptr; cuGetErrorName(src, &s);
            printf("[PATCH] %-18s %-18s 0x%02x->0x%02x  occ=%2d  SYNC_FAILED: %s\n",
                   tc.id, tc.kernel, tc.old_vrc, tc.new_vrc, occ, s ? s : "?");
            FILE* f = open_file(csv_path.c_str(), "a");
            fprintf(f, "%s,%s,0x%02x,0x%02x,SYNC_FAILED_%s,%d,-1,-1,-1.0\n",
                    tc.id, tc.kernel, tc.old_vrc, tc.new_vrc, s ? s : "ERR", occ);
            fclose(f);
            cuMemFree(d_rec); cuModuleUnload(mod); cuCtxDestroy(ctx);
            return;
        }
        if (rep < 0) continue;

        cuMemcpyDtoH(h_rec.data(), d_rec, grid * sizeof(Rec));
        unsigned long long t0 = ~0ull, t1 = 0;
        for (const Rec& r : h_rec) { t0 = std::min(t0, r.t_pre); t1 = std::max(t1, r.t_exit); }
        long long pairs = 0; int max_live = 0;
        overlap_stats(h_rec, pairs, max_live);
        double span_us = (t1 - t0) / 1e3;

        printf("[PATCH] %-18s %-18s 0x%02x->0x%02x rep=%d  occ=%2d  max_live=%2d  pairs=%6lld  span=%7.1f us\n",
               tc.id, tc.kernel, tc.old_vrc, tc.new_vrc, rep, occ, max_live, pairs, span_us);
        FILE* f = open_file(csv_path.c_str(), "a");
        fprintf(f, "%s,%s,0x%02x,0x%02x,OK,%d,%d,%lld,%.3f\n",
                tc.id, tc.kernel, tc.old_vrc, tc.new_vrc, occ, max_live, pairs, span_us);
        fclose(f);

        if (!trace_csv_path.empty()) {
            FILE* ft = open_file(trace_csv_path.c_str(), "a");
            for (int b = 0; b < grid; ++b) {
                const Rec& r = h_rec[b];
                fprintf(ft, "PATCH,%s,0,%d,%d,%d,%d,%u,%llu,,,,%llu,\n",
                        tc.id, hold_us, grid, rep, b, r.smid,
                        static_cast<unsigned long long>(r.t_pre - t0),
                        static_cast<unsigned long long>(r.t_exit - t0));
            }
            fclose(ft);
        }
    }

    cuMemFree(d_rec);
    cuModuleUnload(mod);
    cuCtxDestroy(ctx);
}

static void stage_patch() {
    printf("\n==================== STAGE 1: CUBIN PATCHING (P0..P4e) ====================\n");
    const std::string csv_path = out_path("patch_results.csv");
    {
        FILE* f = open_file(csv_path.c_str(), "w");
        fprintf(f, "id,kernel,old_vrc,new_vrc,status,occ_api,max_live_per_sm,overlap_pairs,span_us\n");
        fclose(f);
    }
    const int bps = 10;   // 1480 CTAs on 148-SM B200: cleanly separates occ = 1, 2, 4, 8, 10!
    const int hold_us = 1000;
    const int reps = 2;
    for (const PatchedCase& tc : kPatchedCases) {
        int status = run_isolated(tc.id, 15, [&] {
            run_one_patched_case(tc, bps, hold_us, reps, csv_path);
        });
        if (status != 0) {
            printf("[PATCH] %-18s CHILD_EXIT=%d\n", tc.id, status);
            FILE* f = open_file(csv_path.c_str(), "a");
            fprintf(f, "%s,%s,0x%02x,0x%02x,CHILD_EXIT_%d,-1,-1,-1,-1.0\n",
                    tc.id, tc.kernel, tc.old_vrc, tc.new_vrc, status);
            fclose(f);
        }
    }
}

static void stage_patch_trace() {
    printf("\n==================== STAGE 1b: PER-CTA PATCH TRACE (grid=1480, W=1000) ====================\n");
    const std::string csv_path   = out_path("patch_trace_summary.csv");
    const std::string trace_path = out_path("patch_trace_grid1480W1000.csv");
    {
        FILE* f = open_file(csv_path.c_str(), "w");
        fprintf(f, "id,kernel,old_vrc,new_vrc,status,occ_api,max_live_per_sm,overlap_pairs,span_us\n");
        fclose(f);
        FILE* ft = open_file(trace_path.c_str(), "w");
        fprintf(ft, "exp,variant,ncols,hold_us,grid,rep,block,smid,t_pre,t_alloc,t_rel,t_del,t_exit,addr\n");
        fclose(ft);
    }
    const int bps = 10;
    const int hold_us = 1000;
    const int reps = 3;
    const char* wanted[] = {
        "P0_orig_plain", "P1b_plain_merc0x80",
        "P0_orig_dormant", "P2_dormant_0x00",
    };
    for (const PatchedCase& tc : kPatchedCases) {
        bool hit = false;
        for (const char* w : wanted) if (std::strcmp(tc.id, w) == 0) hit = true;
        if (!hit) continue;
        int status = run_isolated(tc.id, 15, [&] {
            run_one_patched_case(tc, bps, hold_us, reps, csv_path, trace_path);
        });
        if (status != 0) {
            printf("[PATCH_TRACE] %-18s CHILD_EXIT=%d\n", tc.id, status);
        }
    }
}

// ============================================================================
// STAGE 2: cta_group::2 cluster probes + 1CTA <-> 2CTA shared pool (X5, X6)
// ============================================================================
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(32)
tmem2_plain(Rec* out, unsigned long long hold, int /*arm*/) {
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    hold_ns(hold);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(32)
tmem2_dormant(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (arm) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 32;"
                     :: "r"(slot) : "memory");
        r.addr = read_tmem_base(&tmem_base); r.t_alloc = now();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 32;"
                     :: "r"(r.addr) : "memory");
    }
    hold_ns(hold);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(32)
tmem2_dormant_rel_both(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (arm) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 32;"
                     :: "r"(slot) : "memory");
        r.addr = read_tmem_base(&tmem_base); r.t_alloc = now();
    }
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
    r.t_rel = now();
    hold_ns(hold);
    if (arm) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 32;"
                     :: "r"(r.addr) : "memory");
    }
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(32)
tmem2_dormant_rel_cta0(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (arm) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 32;"
                     :: "r"(slot) : "memory");
        r.addr = read_tmem_base(&tmem_base); r.t_alloc = now();
    }
    if (get_cluster_ctarank() == 0) {
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
        r.t_rel = now();
    }
    hold_ns(hold);
    if (arm) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 32;"
                     :: "r"(r.addr) : "memory");
    }
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

__global__ void __launch_bounds__(32)
k1_dormant(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (arm) {
        tmem_alloc_1cta<32>(slot);
        r.addr = read_tmem_base(&tmem_base);
        tmem_relinquish_1cta();
        tmem_dealloc_1cta<32>(r.addr);
    }
    hold_ns(hold);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

__global__ void __launch_bounds__(32)
k1_dormant_rel(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (arm) { tmem_alloc_1cta<32>(slot); r.addr = read_tmem_base(&tmem_base); }
    tmem_relinquish_1cta(); r.t_rel = now();
    hold_ns(hold);
    if (arm) tmem_dealloc_1cta<32>(r.addr);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

using KernelFn = void (*)(Rec*, unsigned long long, int);

struct SmWindow { unsigned long long start = ~0ull, end = 0; int n = 0; };

static std::unordered_map<uint32_t, SmWindow> windows_by_sm(const std::vector<Rec>& v) {
    std::unordered_map<uint32_t, SmWindow> m;
    for (const Rec& r : v) {
        SmWindow& w = m[r.smid];
        w.start = std::min(w.start, r.t_pre);
        w.end   = std::max(w.end,   r.t_exit);
        ++w.n;
    }
    return m;
}

static void run_cta2_impl() {
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    const int grid = 6 * num_sms;  // 888 CTAs = 444 clusters (even)
    const int hold_us = 1000;
    const int reps = 3;

    Rec* d_rec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rec, grid * sizeof(Rec)));
    std::vector<Rec> h_rec(grid);

    FILE* f = open_file(out_path("cta2_results.csv").c_str(), "w");
    fprintf(f, "variant,rep,occ_blocks,occ_clusters,max_live_per_sm,overlap_pairs,span_us,distinct_sm_pairs\n");

    struct V2 { const char* name; KernelFn fn; };
    const V2 vars[] = {
        {"TMEM2_PLAIN",            tmem2_plain},
        {"TMEM2_DORMANT",          tmem2_dormant},
        {"TMEM2_DORMANT_REL_BOTH", tmem2_dormant_rel_both},
        {"TMEM2_DORMANT_REL_CTA0", tmem2_dormant_rel_cta0},
    };

    for (const V2& v : vars) {
        int occ_blk = 0, occ_cls = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_blk, v.fn, 32, 0));
        cudaLaunchConfig_t lcfg{};
        lcfg.gridDim = dim3(grid, 1, 1);
        lcfg.blockDim = dim3(32, 1, 1);
        cudaLaunchAttribute lattr{};
        lattr.id = cudaLaunchAttributeClusterDimension;
        lattr.val.clusterDim = {2, 1, 1};
        lcfg.attrs = &lattr;
        lcfg.numAttrs = 1;
        cudaError_t crc = cudaOccupancyMaxActiveClusters(&occ_cls, (const void*)v.fn, &lcfg);
        if (crc != cudaSuccess) occ_cls = -1;

        v.fn<<<grid, 32>>>(d_rec, 10'000ull, 0);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int rep = 0; rep < reps; ++rep) {
            CUDA_CHECK(cudaMemset(d_rec, 0, grid * sizeof(Rec)));
            v.fn<<<grid, 32>>>(d_rec, 1000ull * hold_us, 0);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, grid * sizeof(Rec), cudaMemcpyDeviceToHost));

            unsigned long long t0 = ~0ull, t1 = 0;
            for (const Rec& r : h_rec) { t0 = std::min(t0, r.t_pre); t1 = std::max(t1, r.t_exit); }
            long long pairs = 0; int max_live = 0;
            overlap_stats(h_rec, pairs, max_live);
            int diff_sm = 0;
            for (int c = 0; c < grid; c += 2) if (h_rec[c].smid != h_rec[c + 1].smid) ++diff_sm;
            double span_us = (t1 - t0) / 1e3;

            printf("[CTA2] %-24s rep=%d occ_blk=%2d occ_cls=%4d max_live=%2d pairs=%6lld span=%7.1f us diff_sm=%d/%d\n",
                   v.name, rep, occ_blk, occ_cls, max_live, pairs, span_us, diff_sm, grid / 2);
            fprintf(f, "%s,%d,%d,%d,%d,%lld,%.3f,%d\n",
                    v.name, rep, occ_blk, occ_cls, max_live, pairs, span_us, diff_sm);
        }
    }
    fclose(f);
    CUDA_CHECK(cudaFree(d_rec));

    // Cross-kernel 1CTA <-> 2CTA shared pool tests (X5 & X6)
    cudaStream_t s0, s1;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    Rec *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, num_sms * sizeof(Rec)));
    CUDA_CHECK(cudaMalloc(&d_b, num_sms * sizeof(Rec)));
    std::vector<Rec> h_a(num_sms), h_b(num_sms);

    // Warm-up
    k1_dormant<<<num_sms, 32>>>(d_a, 10'000ull, 0);
    k1_dormant_rel<<<num_sms, 32>>>(d_a, 10'000ull, 0);
    tmem2_dormant<<<num_sms, 32>>>(d_b, 10'000ull, 0);
    tmem2_plain<<<num_sms, 32>>>(d_b, 10'000ull, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    struct XCase { const char* name; KernelFn fnA; KernelFn fnB; };
    const XCase xcases[] = {
        {"X5_1CTA_HOLDER_vs_2CTA_DORMANT", k1_dormant,     tmem2_dormant},
        {"X6_1CTA_REL_vs_2CTA_DORMANT",    k1_dormant_rel, tmem2_dormant},
        {"X7_1CTA_HOLDER_vs_2CTA_PLAIN",   k1_dormant,     tmem2_plain},
    };
    FILE* xf = open_file(out_path("cta2_cross_results.csv").c_str(), "w");
    fprintf(xf, "scenario,rep,a_sms,order_ok,b_coresident,b_total,sms_overlap,med_start_minus_Aend_us\n");
    for (const XCase& xc : xcases) {
        for (int rep = 0; rep < 3; ++rep) {
            CUDA_CHECK(cudaMemset(d_a, 0, num_sms * sizeof(Rec)));
            CUDA_CHECK(cudaMemset(d_b, 0, num_sms * sizeof(Rec)));
            CUDA_CHECK(cudaDeviceSynchronize());
            xc.fnA<<<num_sms, 32, 0, s0>>>(d_a, 10'000'000ull, 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            xc.fnB<<<num_sms, 32, 0, s1>>>(d_b,  1'000'000ull, 0);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_a.data(), d_a, num_sms * sizeof(Rec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_b.data(), d_b, num_sms * sizeof(Rec), cudaMemcpyDeviceToHost));

            auto A = windows_by_sm(h_a);
            unsigned long long a_last = 0, b_first = ~0ull;
            for (const Rec& r : h_a) a_last = std::max(a_last, r.t_pre);
            for (const Rec& r : h_b) b_first = std::min(b_first, r.t_pre);
            int cores = 0;
            std::unordered_map<uint32_t, int> ov_sms;
            std::vector<double> deltas;
            for (const Rec& r : h_b) {
                auto it = A.find(r.smid);
                if (it == A.end()) continue;
                deltas.push_back(double((long long)(r.t_pre - it->second.end)) / 1e3);
                if (r.t_pre < it->second.end && it->second.start < r.t_exit) { ++cores; ++ov_sms[r.smid]; }
            }
            double med_d = median(deltas);
            int order_ok = (a_last < b_first) ? 1 : 0;
            printf("[CTA2-X] %-32s rep=%d A=%zu/%d order=%d cores=%3d/%d sms_ov=%3zu med(B_pre-A_end)=%+8.1f us\n",
                   xc.name, rep, A.size(), num_sms, order_ok, cores, num_sms, ov_sms.size(), med_d);
            fprintf(xf, "%s,%d,%zu,%d,%d,%d,%zu,%.3f\n",
                    xc.name, rep, A.size(), order_ok, cores, num_sms, ov_sms.size(), med_d);
        }
    }
    fclose(xf);
    CUDA_CHECK(cudaStreamDestroy(s0));
    CUDA_CHECK(cudaStreamDestroy(s1));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
}

// ============================================================================
// STAGE 3: HOL Blocking Control (LATE vs SMEM_PLAIN, equal vs high priority)
// ============================================================================
constexpr int kBigSmemWords = 40 * 1024 / 4;  // ~40 KB -> occ=5 CTAs/SM

__global__ void __launch_bounds__(32)
k_smem_plain(Rec* out, unsigned long long hold, int /*arm*/) {
    __shared__ uint32_t big[kBigSmemWords];
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    volatile uint32_t* vb = big;
    vb[threadIdx.x * (kBigSmemWords / 32)] = threadIdx.x;
    spin_ns(hold);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

__global__ void __launch_bounds__(32)
k_plain_spin(Rec* out, unsigned long long hold, int /*arm*/) {
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    spin_ns(hold);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

template <int NCOLS, bool EARLY>
__global__ void __launch_bounds__(32)
k_tmem_spin(Rec* out, unsigned long long hold, int /*arm*/) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    tmem_alloc_1cta<NCOLS>(slot);
    r.addr = read_tmem_base(&tmem_base); r.t_alloc = now();
    if constexpr (EARLY) {
        tmem_relinquish_1cta(); r.t_rel = now();
        spin_ns(hold);
    } else {
        spin_ns(hold);
        tmem_relinquish_1cta(); r.t_rel = now();
    }
    tmem_dealloc_1cta<NCOLS>(r.addr); r.t_del = now();
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

__global__ void __launch_bounds__(32)
k_dormant_rel_spin(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (arm) { tmem_alloc_1cta<32>(slot); r.addr = read_tmem_base(&tmem_base); r.t_alloc = now(); }
    tmem_relinquish_1cta(); r.t_rel = now();
    spin_ns(hold);
    if (arm) { tmem_dealloc_1cta<32>(r.addr); r.t_del = now(); }
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

static void spin_host_us(double us) {
    using clk = std::chrono::steady_clock;
    auto until = clk::now() + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double, std::micro>(us));
    while (clk::now() < until) {}
}

static void run_hol_impl() {
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    int occ_late = 0, occ_smem = 0, occ_plain = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_late,  k_tmem_spin<32, false>, 32, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_smem,  k_smem_plain,           32, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_plain, k_plain_spin,           32, 0));
    printf("[HOL] occupancy: late=%d smem_plain=%d plain=%d blocks/SM\n", occ_late, occ_smem, occ_plain);

    const int waves = 24;
    const int ga_late = waves * num_sms;                 // 24 waves at 1 CTA/SM
    const int ga_smem = occ_smem * waves * num_sms;      // 24 waves at occ_smem CTAs/SM
    const int gb = 8 * num_sms;
    const unsigned long long hold_a = 200'000ull;        // 200 us
    const unsigned long long hold_b =  10'000ull;        //  10 us

    Rec *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, std::max(ga_late, ga_smem) * sizeof(Rec)));
    CUDA_CHECK(cudaMalloc(&d_b, gb * sizeof(Rec)));
    std::vector<Rec> h_a(std::max(ga_late, ga_smem)), h_b(gb);

    int least = 0, greatest = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    cudaStream_t s_low_a, s_low_b, s_high_b;
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_low_a,  cudaStreamNonBlocking, least));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_low_b,  cudaStreamNonBlocking, least));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_high_b, cudaStreamNonBlocking, greatest));

    // Warmup
    k_tmem_spin<32, false><<<num_sms, 32>>>(d_a, 1000ull, 0);
    k_smem_plain<<<num_sms, 32>>>(d_a, 1000ull, 0);
    k_plain_spin<<<num_sms, 32>>>(d_b, 1000ull, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    struct HCase { const char* name; KernelFn fnA; int ga; bool high_prio_b; };
    const HCase hcases[] = {
        {"LATE_24w_equal_prio",  k_tmem_spin<32, false>, ga_late, false},
        {"LATE_24w_high_prio",   k_tmem_spin<32, false>, ga_late, true},
        {"SMEM_24w_equal_prio",  k_smem_plain,           ga_smem, false},
        {"SMEM_24w_high_prio",   k_smem_plain,           ga_smem, true},
    };

    FILE* f = open_file(out_path("hol_control.csv").c_str(), "w");
    fprintf(f, "case,rep,ga,gb,a_span_us,a_last_dispatch_us,b_first_start_us,b_minus_a_last_dispatch_us,b_span_us,a_max_cta_dur_us,a_max_live\n");

    for (const HCase& hc : hcases) {
        cudaStream_t sb = hc.high_prio_b ? s_high_b : s_low_b;
        for (int rep = 0; rep < 3; ++rep) {
            CUDA_CHECK(cudaMemsetAsync(d_a, 0, hc.ga * sizeof(Rec), s_low_a));
            CUDA_CHECK(cudaMemsetAsync(d_b, 0, gb * sizeof(Rec), sb));
            CUDA_CHECK(cudaDeviceSynchronize());

            hc.fnA<<<hc.ga, 32, 0, s_low_a>>>(d_a, hold_a, 0);
            spin_host_us(20);
            k_plain_spin<<<gb, 32, 0, sb>>>(d_b, hold_b, 0);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemcpy(h_a.data(), d_a, hc.ga * sizeof(Rec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_b.data(), d_b, gb * sizeof(Rec), cudaMemcpyDeviceToHost));

            unsigned long long t0 = ~0ull, a_last_disp = 0, a_end = 0, b_first = ~0ull, b_end = 0;
            unsigned long long a_max_dur = 0;
            for (int i = 0; i < hc.ga; ++i) {
                t0 = std::min(t0, h_a[i].t_pre);
                a_last_disp = std::max(a_last_disp, h_a[i].t_pre);
                a_end = std::max(a_end, h_a[i].t_exit);
                a_max_dur = std::max(a_max_dur, h_a[i].t_exit - h_a[i].t_pre);
            }
            for (int i = 0; i < gb; ++i) {
                t0 = std::min(t0, h_b[i].t_pre);
                b_first = std::min(b_first, h_b[i].t_pre);
                b_end = std::max(b_end, h_b[i].t_exit);
            }
            std::vector<Rec> ha_sub(h_a.begin(), h_a.begin() + hc.ga);
            long long apairs = 0; int amax_live = 0;
            overlap_stats(ha_sub, apairs, amax_live);

            double a_span = (a_end - t0) / 1e3;
            double a_ld   = (a_last_disp - t0) / 1e3;
            double b_fs   = (b_first - t0) / 1e3;
            double gap    = double((long long)(b_first - a_last_disp)) / 1e3;
            double b_span = (b_end - b_first) / 1e3;
            double a_mdur = a_max_dur / 1e3;

            printf("[HOL] %-22s rep=%d a_span=%6.1f a_last_disp=%6.1f b_first=%6.1f (B-Ald=%+7.1f us) b_span=%5.1f a_max_dur=%5.1f a_live=%d\n",
                   hc.name, rep, a_span, a_ld, b_fs, gap, b_span, a_mdur, amax_live);
            fprintf(f, "%s,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d\n",
                    hc.name, rep, hc.ga, gb, a_span, a_ld, b_fs, gap, b_span, a_mdur, amax_live);
        }
    }
    fclose(f);
    CUDA_CHECK(cudaStreamDestroy(s_low_a));
    CUDA_CHECK(cudaStreamDestroy(s_low_b));
    CUDA_CHECK(cudaStreamDestroy(s_high_b));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
}

// ============================================================================
// STAGE 4: Unified Capacity Cliff Sweep (bps = 8, 12, 14, 15, 16, 24)
// ============================================================================
static void run_perf_cliff_impl() {
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));

    const int bps_list[] = {8, 12, 14, 15, 16, 24};
    const int work_list[] = {5, 10, 20, 50};
    const int reps = 3;

    struct PV { const char* name; KernelFn fn; int ncols; };
    const PV vars[] = {
        {"NO_TCGEN05",         k_plain_spin,            0},
        {"DORMANT_RELINQUISH", k_dormant_rel_spin,      0},
        {"EARLY_32",           k_tmem_spin<32, true>,  32},
        {"EARLY_64",           k_tmem_spin<64, true>,  64},
        {"LATE_32",            k_tmem_spin<32, false>, 32},
    };

    const int max_grid = 24 * num_sms;
    Rec* d_rec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rec, max_grid * sizeof(Rec)));
    std::vector<Rec> h_rec(max_grid);

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    FILE* fs = open_file(out_path("perf_cliff_summary.csv").c_str(), "w");
    fprintf(fs, "blocks_per_sm,work_us,variant,ncols,rep,event_us,span_us,dispatch_us,max_ctas_per_sm,min_ctas_per_sm,blocked_gt1us,max_alloc_wait_us\n");
    FILE* fc = open_file(out_path("perf_cliff_ctas_14_15_16.csv").c_str(), "w");
    fprintf(fc, "blocks_per_sm,work_us,variant,rep,block,smid,t_pre,t_alloc,t_rel,t_exit\n");

    for (const PV& v : vars) {
        v.fn<<<num_sms, 32>>>(d_rec, 1000ull, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int bps : bps_list) {
        const int grid = bps * num_sms;
        for (int w : work_list) {
            for (const PV& v : vars) {
                v.fn<<<grid, 32>>>(d_rec, 1000ull * w, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                for (int rep = 0; rep < reps; ++rep) {
                    CUDA_CHECK(cudaMemset(d_rec, 0, grid * sizeof(Rec)));
                    CUDA_CHECK(cudaEventRecord(e0));
                    v.fn<<<grid, 32>>>(d_rec, 1000ull * w, 0);
                    CUDA_CHECK(cudaEventRecord(e1));
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    float ms = 0.f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                    CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, grid * sizeof(Rec), cudaMemcpyDeviceToHost));

                    unsigned long long t0 = ~0ull, t_last_pre = 0, t_end = 0;
                    std::map<uint32_t, int> cnt;
                    int blocked = 0;
                    double max_wait = 0.0;
                    for (int b = 0; b < grid; ++b) {
                        const Rec& r = h_rec[b];
                        t0 = std::min(t0, r.t_pre);
                        t_last_pre = std::max(t_last_pre, r.t_pre);
                        t_end = std::max(t_end, r.t_exit);
                        cnt[r.smid]++;
                        if (r.t_alloc) {
                            double wt = double((long long)(r.t_alloc - r.t_pre)) / 1e3;
                            if (wt > 1.0) ++blocked;
                            if (wt > max_wait) max_wait = wt;
                        }
                    }
                    int nmax = 0, nmin = INT_MAX;
                    for (auto& [s, c] : cnt) { nmax = std::max(nmax, c); nmin = std::min(nmin, c); }
                    double span_us = (t_end - t0) / 1e3;
                    double disp_us = (t_last_pre - t0) / 1e3;

                    fprintf(fs, "%d,%d,%s,%d,%d,%.3f,%.3f,%.3f,%d,%d,%d,%.3f\n",
                            bps, w, v.name, v.ncols, rep, ms * 1e3, span_us, disp_us, nmax, nmin, blocked, max_wait);
                    if (rep == 0 && (bps == 14 || bps == 15 || bps == 16)) {
                        for (int b = 0; b < grid; ++b) {
                            const Rec& r = h_rec[b];
                            fprintf(fc, "%d,%d,%s,%d,%d,%u,%llu,%lld,%lld,%llu\n",
                                    bps, w, v.name, rep, b, r.smid, r.t_pre - t0,
                                    r.t_alloc ? (long long)(r.t_alloc - t0) : -1LL,
                                    r.t_rel   ? (long long)(r.t_rel   - t0) : -1LL,
                                    r.t_exit - t0);
                        }
                    }
                    if (rep == 0 && w == 50) {
                        printf("[CLIFF] bps=%2d W=50 %-18s span=%7.1f us disp=%6.1f us n=[%2d..%2d] blk=%3d max_wt=%5.1f us\n",
                               bps, v.name, span_us, disp_us, nmin, nmax, blocked, max_wait);
                    }
                }
            }
        }
    }

    fclose(fs);
    fclose(fc);
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaFree(d_rec));
}

// ============================================================================
// STAGE 2x (opt-in): 1CTA <-> 2CTA shared pool in BOTH directions (X5..X11)
//   X5-X7  : same-process rerun of the original A=1CTA, B=2CTA cases.
//   X8-X10 : reverse direction, A=2CTA, B=1CTA (holder / both-relinquish / plain control).
//   X11    : A=2CTA where only cluster rank 0 relinquishes. Per-SM accounting predicts
//            B gets in on exactly the SMs hosting A's rank-0 CTAs, and on none of rank 1's.
// A: num_sms CTAs, 10 ms hold, stream s0. B: num_sms CTAs, 1 ms hold, stream s1, 2 ms later.
// All kernels arm=0: no TMEM is allocated; only the 0x80 charge / relinquish is exercised.
// ============================================================================
__global__ void __launch_bounds__(32)
k1_plain(Rec* out, unsigned long long hold, int /*arm*/) {
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    hold_ns(hold);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

static void run_cta2x_impl() {
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    if (num_sms % 2) { printf("[CTA2X] odd SM count %d, skipping\n", num_sms); return; }

    struct XCase { const char* name; KernelFn fnA; bool a_is_2cta; KernelFn fnB; bool b_is_2cta; };
    const XCase xcases[] = {
        {"X5_1CTA_HOLDER_vs_2CTA_DORMANT",   k1_dormant,             false, tmem2_dormant, true},
        {"X6_1CTA_REL_vs_2CTA_DORMANT",      k1_dormant_rel,         false, tmem2_dormant, true},
        {"X7_1CTA_HOLDER_vs_2CTA_PLAIN",     k1_dormant,             false, tmem2_plain,   true},
        {"X8_2CTA_HOLDER_vs_1CTA_DORMANT",   tmem2_dormant,          true,  k1_dormant,    false},
        {"X9_2CTA_RELBOTH_vs_1CTA_DORMANT",  tmem2_dormant_rel_both, true,  k1_dormant,    false},
        {"X10_2CTA_HOLDER_vs_1CTA_PLAIN",    tmem2_dormant,          true,  k1_plain,      false},
        {"X11_2CTA_RELCTA0_vs_1CTA_DORMANT", tmem2_dormant_rel_cta0, true,  k1_dormant,    false},
    };

    // Occupancy API view of every kernel involved (blocks/SM).
    {
        struct K { const char* n; KernelFn f; };
        const K ks[] = {{"k1_dormant", k1_dormant}, {"k1_dormant_rel", k1_dormant_rel}, {"k1_plain", k1_plain},
                        {"tmem2_plain", tmem2_plain}, {"tmem2_dormant", tmem2_dormant},
                        {"tmem2_dormant_rel_both", tmem2_dormant_rel_both},
                        {"tmem2_dormant_rel_cta0", tmem2_dormant_rel_cta0}};
        for (const K& k : ks) {
            int occ = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k.f, 32, 0));
            printf("[CTA2X] occ_api %-24s %d blocks/SM\n", k.n, occ);
        }
    }

    cudaStream_t s0, s1;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    Rec *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, num_sms * sizeof(Rec)));
    CUDA_CHECK(cudaMalloc(&d_b, num_sms * sizeof(Rec)));
    std::vector<Rec> h_a(num_sms), h_b(num_sms);

    // Warm-up every kernel (module load, cluster launch path).
    for (KernelFn f : {k1_dormant, k1_dormant_rel, k1_plain, tmem2_dormant, tmem2_plain,
                       tmem2_dormant_rel_both, tmem2_dormant_rel_cta0}) {
        f<<<num_sms, 32>>>(d_a, 10'000ull, 0);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    FILE* xf = open_file(out_path("cta2x_results.csv").c_str(), "w");
    fprintf(xf, "scenario,rep,a_sms,a_rank0_sms,a_rank1_sms,a_pairs_split,order_ok,b_coresident,b_total,"
                "sms_overlap,b_cores_on_rank0_sms,b_cores_on_rank1_sms,a_span_us,b_span_us,"
                "med_start_minus_Aend_us,b_first_minus_a_last_exit_us\n");
    FILE* tf = open_file(out_path("cta2x_trace.csv").c_str(), "w");
    fprintf(tf, "scenario,rep,kernel,idx,cluster_rank,smid,t_pre_ns,t_exit_ns\n");

    for (const XCase& xc : xcases) {
        for (int rep = 0; rep < 3; ++rep) {
            CUDA_CHECK(cudaMemset(d_a, 0, num_sms * sizeof(Rec)));
            CUDA_CHECK(cudaMemset(d_b, 0, num_sms * sizeof(Rec)));
            CUDA_CHECK(cudaDeviceSynchronize());
            xc.fnA<<<num_sms, 32, 0, s0>>>(d_a, 10'000'000ull, 0);
            CUDA_CHECK(cudaGetLastError());
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            xc.fnB<<<num_sms, 32, 0, s1>>>(d_b,  1'000'000ull, 0);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_a.data(), d_a, num_sms * sizeof(Rec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_b.data(), d_b, num_sms * sizeof(Rec), cudaMemcpyDeviceToHost));

            // 1-D grid, __cluster_dims__(2,1,1): %cluster_ctarank == blockIdx.x % 2.
            auto A = windows_by_sm(h_a);
            std::unordered_map<uint32_t, int> a_rank_of_sm;  // -1 = 1CTA kernel, 2 = mixed
            int a_pairs_split = 0;
            for (int i = 0; i < num_sms; ++i) {
                const int rk = xc.a_is_2cta ? (i % 2) : -1;
                auto [it, fresh] = a_rank_of_sm.emplace(h_a[i].smid, rk);
                if (!fresh && it->second != rk) it->second = 2;
            }
            if (xc.a_is_2cta)
                for (int i = 0; i < num_sms; i += 2) if (h_a[i].smid != h_a[i + 1].smid) ++a_pairs_split;
            int a_r0 = 0, a_r1 = 0;
            for (auto& [sm, rk] : a_rank_of_sm) { if (rk == 0) ++a_r0; else if (rk == 1) ++a_r1; }

            unsigned long long a_first = ~0ull, a_last_pre = 0, a_last_exit = 0;
            unsigned long long b_first = ~0ull, b_last_exit = 0;
            for (const Rec& r : h_a) { a_first = std::min(a_first, r.t_pre); a_last_pre = std::max(a_last_pre, r.t_pre);
                                       a_last_exit = std::max(a_last_exit, r.t_exit); }
            for (const Rec& r : h_b) { b_first = std::min(b_first, r.t_pre); b_last_exit = std::max(b_last_exit, r.t_exit); }

            int cores = 0, cores_r0 = 0, cores_r1 = 0;
            std::unordered_map<uint32_t, int> ov_sms;
            std::vector<double> deltas;
            for (const Rec& r : h_b) {
                auto it = A.find(r.smid);
                if (it == A.end()) continue;
                deltas.push_back(double((long long)(r.t_pre - it->second.end)) / 1e3);
                if (r.t_pre < it->second.end && it->second.start < r.t_exit) {
                    ++cores; ++ov_sms[r.smid];
                    const int rk = a_rank_of_sm[r.smid];
                    if (rk == 0) ++cores_r0; else if (rk == 1) ++cores_r1;
                }
            }
            const double med_d = median(deltas);
            const int order_ok = (a_last_pre < b_first) ? 1 : 0;
            const double a_span = double(a_last_exit - a_first) / 1e3;
            const double b_span = double(b_last_exit - b_first) / 1e3;
            const double b_gap  = double((long long)(b_first - a_last_exit)) / 1e3;

            printf("[CTA2X] %-34s rep=%d A_sms=%3zu r0/r1=%3d/%3d split=%3d order=%d cores=%3d/%d "
                   "sms_ov=%3zu on_r0=%3d on_r1=%3d A_span=%8.1f B_span=%8.1f med(B_pre-A_end)=%+9.3f "
                   "B_first-A_lastexit=%+9.3f us\n",
                   xc.name, rep, A.size(), a_r0, a_r1, a_pairs_split, order_ok, cores, num_sms,
                   ov_sms.size(), cores_r0, cores_r1, a_span, b_span, med_d, b_gap);
            fprintf(xf, "%s,%d,%zu,%d,%d,%d,%d,%d,%d,%zu,%d,%d,%.3f,%.3f,%.3f,%.3f\n",
                    xc.name, rep, A.size(), a_r0, a_r1, a_pairs_split, order_ok, cores, num_sms,
                    ov_sms.size(), cores_r0, cores_r1, a_span, b_span, med_d, b_gap);
            for (int i = 0; i < num_sms; ++i) {
                fprintf(tf, "%s,%d,A,%d,%d,%u,%llu,%llu\n", xc.name, rep, i, xc.a_is_2cta ? i % 2 : -1,
                        h_a[i].smid, h_a[i].t_pre, h_a[i].t_exit);
                fprintf(tf, "%s,%d,B,%d,%d,%u,%llu,%llu\n", xc.name, rep, i, xc.b_is_2cta ? i % 2 : -1,
                        h_b[i].smid, h_b[i].t_pre, h_b[i].t_exit);
            }
        }
    }
    fclose(xf);
    fclose(tf);
    CUDA_CHECK(cudaStreamDestroy(s0));
    CUDA_CHECK(cudaStreamDestroy(s1));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
}

int main(int argc, char** argv) {
    printf("# run dir: %s\n", run_dir().c_str());
    const std::string mode = argc > 1 ? argv[1] : "all";

    if (mode == "all" || mode == "patch") {
        stage_patch();
    }
    if (mode == "patch_trace") {
        stage_patch_trace();
    }
    if (mode == "all" || mode == "cta2") {
        printf("\n==================== STAGE 2: CTA_GROUP::2 & CROSS-POOL ====================\n");
        int rc = run_isolated("cta2", 30, [] { run_cta2_impl(); });
        if (rc != 0) printf("[CTA2] FAILED rc=%d\n", rc);
    }
    if (mode == "cta2x") {
        printf("\n==================== STAGE 2x: 1CTA <-> 2CTA POOL, BOTH DIRECTIONS ====================\n");
        int rc = run_isolated("cta2x", 30, [] { run_cta2x_impl(); });
        if (rc != 0) printf("[CTA2X] FAILED rc=%d\n", rc);
    }
    if (mode == "all" || mode == "hol") {
        printf("\n==================== STAGE 3: HOL BLOCKING CONTROL ====================\n");
        int rc = run_isolated("hol", 30, [] { run_hol_impl(); });
        if (rc != 0) printf("[HOL] FAILED rc=%d\n", rc);
    }
    if (mode == "all" || mode == "perf_cliff") {
        printf("\n==================== STAGE 4: UNIFIED CAPACITY CLIFF ====================\n");
        int rc = run_isolated("perf_cliff", 60, [] { run_perf_cliff_impl(); });
        if (rc != 0) printf("[CLIFF] FAILED rc=%d\n", rc);
    }
    printf("\n# ALL REQUESTED STAGES COMPLETE\n");
    return 0;
}
