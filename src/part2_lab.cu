// @name:  part2_lab
// @arch:  sm_100a
// @flags: -lcuda
// rev: 3 (add followup stage: symmetric 2x2 die ping, B1+B2 vs VRC under PDL, c0_0K/c4_1K trace)
//
// part2_lab.cu — Comprehensive B200 Part 2 verification suite:
//   1. pool    : Exact P=128 lock (0x2A=42->3, 0x2B=43->2, 0x0A->12, 0x0B->11)
//                + cross-kernel additive knife-edge (A=48 vs A=49 + high-prio B=32).
//   2. cadence : SM bimodality / uneven admission cadence with simultaneous clock64()
//                + globaltimer, clock query/lock (or cold vs hot DVFS), mechanism sweep
//                (EARLY_32, DORMANT_REL, PATCH_RELONLY_0x80, PATCH_PLAIN_0x80_H0,
//                 PATCH_PLAIN_0x40_H0, EARLY_32_G768), and 3-process stability test.
//   3. pdl     : PDL x VRC matrix:
//                - 1-wave NO_RELINQUISH (512 & 32 cols) vs EARLY_REL -> tcgen05 / plain
//                - Uncapped 16/SM warp-starved A vs VRC-capped A (8/SM, 6/SM) -> uncharged B
//                - Complementary VRC charges under PDL (21->1 vs 3; 48 vs 49 -> 32)
//                - 3-stage alternating PDL chain (capped A -> uncharged B -> capped C)
//                - Multi-wave HOL x PDL (4w LATE, 4w SMEM, 2w VRC16, 4w EARLY32, vs 2-stream)
//   4. u3      : U3 carveout reality check on B200:
//                - (carveout_pct x S_pad) sweep: cudaOccupancy, live max_live_per_sm,
//                  ncu launch__shared_mem_config_size, + L1 pointer-chase capacity knee.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <numeric>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "../build/part2_cubins.h"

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

#define CU_CHECK(call)                                                  \
do {                                                                    \
    CUresult err_ = (call);                                             \
    if (err_ != CUDA_SUCCESS) {                                         \
        const char* name_ = nullptr;                                    \
        cuGetErrorName(err_, &name_);                                   \
        fprintf(stderr, "CU Error at %s:%d: %s -> %s (%d)\n",           \
                __FILE__, __LINE__, #call, name_ ? name_ : "?", int(err_)); \
        std::fflush(stderr);                                            \
        _exit(2);                                                       \
    }                                                                   \
} while (0)

constexpr uint32_t kNoAddr = 0xFFFFFFFFu;

struct ClkRec {
    unsigned long long gt_pre, gt_alloc, gt_rel, gt_exit;
    unsigned long long clk_pre, clk_alloc, clk_rel, clk_exit;
    uint32_t smid, addr;
};

struct PdlRec {
    unsigned long long t_pre, t_mid, t_rel, t_exit;
    uint32_t smid, pad;
};

// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ unsigned long long now_gt() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ unsigned long long now_clk() {
    unsigned long long c;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory");
    return c;
}

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

__device__ __forceinline__ void spin_gt(unsigned long long ns) {
    if (ns == 0) return;
    const unsigned long long t0 = now_gt();
    while (now_gt() - t0 < ns) {}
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

// ---------------------------------------------------------------- run_dir / utils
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

static double median(std::vector<double> x) {
    if (x.empty()) return 0.0;
    std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end());
    return x[x.size() / 2];
}

static void spin_host_us(double us) {
    using clk = std::chrono::steady_clock;
    auto until = clk::now() + std::chrono::duration_cast<clk::duration>(
        std::chrono::duration<double, std::micro>(us));
    while (clk::now() < until) {}
}

template <typename RecT>
static void overlap_stats_generic(const std::vector<RecT>& v,
                                  unsigned long long (*get_start)(const RecT&),
                                  unsigned long long (*get_end)(const RecT&),
                                  long long& pairs, int& max_conc) {
    std::map<uint32_t, std::vector<const RecT*>> by_sm;
    for (const RecT& r : v) by_sm[r.smid].push_back(&r);
    pairs = 0;
    max_conc = 0;
    for (auto& [sm, list] : by_sm) {
        std::sort(list.begin(), list.end(),
                  [&](const RecT* a, const RecT* b) { return get_start(*a) < get_start(*b); });
        for (size_t i = 0; i < list.size(); ++i)
            for (size_t j = i + 1; j < list.size() && get_start(*list[j]) < get_end(*list[i]); ++j)
                ++pairs;
        std::vector<std::pair<unsigned long long, int>> ev;
        ev.reserve(list.size() * 2);
        for (const RecT* r : list) {
            ev.push_back({get_start(*r), +1});
            ev.push_back({get_end(*r), -1});
        }
        std::sort(ev.begin(), ev.end());
        int cur = 0;
        for (auto& e : ev) { cur += e.second; max_conc = std::max(max_conc, cur); }
    }
}

static unsigned long long clk_start(const ClkRec& r) { return r.gt_pre; }
static unsigned long long clk_end(const ClkRec& r) { return r.gt_exit; }
static unsigned long long pdl_start(const PdlRec& r) { return r.t_pre; }
static unsigned long long pdl_end(const PdlRec& r) { return r.t_exit; }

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
// DEVICE KERNELS (compiled into main binary)
// ============================================================================

// Cross-SM global-memory atomic ping-pong kernel to map physical B200 Die 0 vs Die 1 (NV-HBI hop)
__global__ void __launch_bounds__(32)
k_die_ping(volatile uint32_t* flag, uint32_t sm_a, uint32_t sm_b, int rounds,
           unsigned long long* out_clk, int* out_ok) {
    if (threadIdx.x != 0) return;
    const uint32_t sm = get_smid();
    if (sm != sm_a && sm != sm_b) return;
    const unsigned long long timeout = 40'000'000ull; // ~20 ms safety cap
    if (sm == sm_a) {
        // Handshake ready: wait for B to announce arrival (flag == 1)
        unsigned long long ts = now_clk();
        while (atomicAdd(const_cast<uint32_t*>(flag), 0u) != 1u) {
            if (now_clk() - ts > timeout) { *out_ok = 0; return; }
        }
        unsigned long long c0 = now_clk();
        for (int r = 1; r <= rounds; ++r) {
            uint32_t send_v = uint32_t(2 * r);
            uint32_t wait_v = uint32_t(2 * r + 1);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flag), "r"(send_v) : "memory");
            unsigned long long w0 = now_clk();
            uint32_t v = 0;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
                if (now_clk() - w0 > timeout) { *out_ok = 0; return; }
            } while (v != wait_v);
        }
        unsigned long long c1 = now_clk();
        *out_clk = c1 - c0;
        *out_ok  = 1;
    } else {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flag), "r"(1u) : "memory");
        for (int r = 1; r <= rounds; ++r) {
            uint32_t wait_v = uint32_t(2 * r);
            uint32_t send_v = uint32_t(2 * r + 1);
            unsigned long long w0 = now_clk();
            uint32_t v = 0;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
                if (now_clk() - w0 > timeout) return;
            } while (v != wait_v);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flag), "r"(send_v) : "memory");
        }
    }
}

// Heavy FP32 FMA warmup to force B200 boost clock when nvidia-smi -lgc is unavailable
__global__ void k_boost_warmup(float* out, int iters) {
    float a = 1.0001f + 0.0001f * threadIdx.x;
    float b = 0.9999f;
    float c = 0.0001f * blockIdx.x;
    #pragma unroll 4
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, b, c);
        b = fmaf(b, a, 1e-6f);
    }
    if (out && threadIdx.x == 0) out[blockIdx.x] = a + b;
}

// Cadence probes with BOTH globaltimer AND clock64
template <int NCOLS>
__global__ void __launch_bounds__(32)
k_cad_early_clk(ClkRec* out, unsigned long long hold_ns, int /*arm*/) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    ClkRec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.gt_pre  = now_gt();
    r.clk_pre = now_clk();
    tmem_alloc_1cta<NCOLS>(slot);
    r.addr      = read_tmem_base(&tmem_base);
    r.clk_alloc = now_clk();
    r.gt_alloc  = now_gt();
    tmem_relinquish_1cta();
    r.clk_rel   = now_clk();
    r.gt_rel    = now_gt();
    spin_gt(hold_ns);
    tmem_dealloc_1cta<NCOLS>(r.addr);
    r.clk_exit = now_clk();
    r.gt_exit  = now_gt();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

__global__ void __launch_bounds__(32)
k_cad_dormant_rel_clk(ClkRec* out, unsigned long long hold_ns, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    ClkRec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.gt_pre  = now_gt();
    r.clk_pre = now_clk();
    if (arm) {
        tmem_alloc_1cta<32>(slot);
        r.addr      = read_tmem_base(&tmem_base);
        r.clk_alloc = now_clk();
        r.gt_alloc  = now_gt();
    }
    tmem_relinquish_1cta();
    r.clk_rel = now_clk();
    r.gt_rel  = now_gt();
    spin_gt(hold_ns);
    if (arm) tmem_dealloc_1cta<32>(r.addr);
    r.clk_exit = now_clk();
    r.gt_exit  = now_gt();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// --- PDL x tcgen05 kernels ---
// Primary: Plain (VRC=0)
__global__ void __launch_bounds__(32)
k_pdl_prim_plain(PdlRec* out, unsigned long long hold_ns) {
    PdlRec r{};
    r.smid  = get_smid();
    r.t_pre = now_gt();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    r.t_mid = now_gt();
    spin_gt(hold_ns);
    r.t_exit = now_gt();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// Primary: tcgen05 NO_RELINQUISH (CUTLASS FMHA / DeepGEMM pattern) or EARLY_REL
template <int NCOLS, bool EARLY_REL>
__global__ void __launch_bounds__(32)
k_pdl_prim_tmem(PdlRec* out, unsigned long long hold_ns) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    PdlRec r{};
    r.smid  = get_smid();
    r.t_pre = now_gt();
    tmem_alloc_1cta<NCOLS>(slot);
    uint32_t addr = read_tmem_base(&tmem_base);
    if constexpr (EARLY_REL) {
        tmem_relinquish_1cta();
        r.t_rel = now_gt();
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    r.t_mid = now_gt();
    spin_gt(hold_ns);
    tmem_dealloc_1cta<NCOLS>(addr);
    r.t_exit = now_gt();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// Primary: SMEM-capped multi-wave (~40 KB static SMEM -> occ=5, VRC=0)
constexpr int kPdlSmemWords = 40 * 1024 / 4;
__global__ void __launch_bounds__(32)
k_pdl_prim_smem(PdlRec* out, unsigned long long hold_ns) {
    __shared__ uint32_t big[kPdlSmemWords];
    PdlRec r{};
    r.smid  = get_smid();
    r.t_pre = now_gt();
    volatile uint32_t* vb = big;
    vb[threadIdx.x * (kPdlSmemWords / 32)] = threadIdx.x;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    r.t_mid = now_gt();
    spin_gt(hold_ns);
    r.t_exit = now_gt();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// Dependent: Plain (VRC=0)
__global__ void __launch_bounds__(32)
k_pdl_dep_plain(PdlRec* out, unsigned long long body_ns, int do_wait) {
    PdlRec r{};
    r.smid  = get_smid();
    r.t_pre = now_gt();
    if (do_wait) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        __syncwarp();
        r.t_mid = now_gt();
    }
    spin_gt(body_ns);
    r.t_exit = now_gt();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// Dependent: tcgen05 (VRC=0x80), executes prologue & griddepcontrol.wait BEFORE tcgen05.alloc!
template <int NCOLS>
__global__ void __launch_bounds__(32)
k_pdl_dep_tmem(PdlRec* out, unsigned long long body_ns, int do_wait) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    PdlRec r{};
    r.smid  = get_smid();
    r.t_pre = now_gt();
    // Prologue would issue TMA weight prefetches here (zero TMEM use yet!)
    if (do_wait) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        __syncwarp();
        r.t_mid = now_gt();
    }
    tmem_alloc_1cta<NCOLS>(slot);
    uint32_t addr = read_tmem_base(&tmem_base);
    tmem_relinquish_1cta();
    r.t_rel = now_gt();
    spin_gt(body_ns);
    tmem_dealloc_1cta<NCOLS>(addr);
    r.t_exit = now_gt();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// Middle stage for 3-stage alternating PDL chain (uncharged B: wait -> launch_dependents -> spin)
__global__ void __launch_bounds__(128, 16)
k_pdl_mid_uncharged_128(PdlRec* out, unsigned long long body_ns) {
    PdlRec r{};
    r.smid = get_smid();
    if (threadIdx.x == 0) r.t_pre = now_gt();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) r.t_mid = now_gt();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (threadIdx.x == 0) r.t_rel = now_gt();
    if (body_ns > 0) {
        if (threadIdx.x == 0) {
            const unsigned long long t0 = now_gt();
            while (now_gt() - t0 < body_ns) {}
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        r.t_exit = now_gt();
        if (out) out[blockIdx.x] = r;
    }
}

// --- U3 Carveout & L1 Pointer-Chase Kernels ---
__global__ void __launch_bounds__(128, 16)
k_u3_probe(PdlRec* out, unsigned long long hold_ns) {
    extern __shared__ uint8_t dyn_smem[];
    PdlRec r{};
    r.smid = get_smid();
    if (threadIdx.x == 0) r.t_pre = now_gt();
    // Touch 1 byte only if hold_ns != 0xDEAD (keep dynamic smem live without OOB when S_pad=0)
    if (hold_ns > 0) {
        if (threadIdx.x == 0) {
            const unsigned long long t0 = now_gt();
            while (now_gt() - t0 < hold_ns) {}
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        r.t_exit = now_gt();
        if (out) out[blockIdx.x] = r;
    }
}

// Primary 128-thread kernel with dynamic SMEM pad for B1+B2 vs VRC PDL head-to-head
__global__ void __launch_bounds__(128, 16)
k_pdl_prim_smem_pad(PdlRec* out, unsigned long long hold_ns) {
    extern __shared__ uint8_t dyn_smem[];
    PdlRec r{};
    r.smid = get_smid();
    if (threadIdx.x == 0) r.t_pre = now_gt();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (threadIdx.x == 0) r.t_mid = now_gt();
    if (hold_ns > 0) {
        if (threadIdx.x == 0) {
            const unsigned long long t0 = now_gt();
            while (now_gt() - t0 < hold_ns) {}
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        r.t_exit = now_gt();
        if (out) out[blockIdx.x] = r;
    }
}

// Dependent 128-thread kernel (VRC=0) for B1+B2 vs VRC PDL head-to-head
__global__ void __launch_bounds__(128, 16)
k_pdl_dep_u3_128(PdlRec* out, unsigned long long body_ns) {
    PdlRec r{};
    r.smid = get_smid();
    if (threadIdx.x == 0) r.t_pre = now_gt();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) r.t_mid = now_gt();
    if (body_ns > 0) {
        if (threadIdx.x == 0) {
            const unsigned long long t0 = now_gt();
            while (now_gt() - t0 < body_ns) {}
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        r.t_exit = now_gt();
        if (out) out[blockIdx.x] = r;
    }
}

// Single-CTA L1 pointer-chase kernel to measure physical L1 data cache capacity knee
__global__ void __launch_bounds__(128, 16)
k_u3_l1_chase(const uint32_t* __restrict__ next_idx, int steps, int warmup_steps,
              unsigned long long* out_clk, uint32_t* out_sink) {
    extern __shared__ uint8_t dyn_smem[];
    if (threadIdx.x != 0) return;
    uint32_t idx = 0;
    // Warmup L1
    for (int i = 0; i < warmup_steps; ++i) {
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(next_idx + idx));
    }
    unsigned long long c0 = now_clk();
    for (int i = 0; i < steps; ++i) {
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(next_idx + idx));
    }
    unsigned long long c1 = now_clk();
    *out_clk  = c1 - c0;
    *out_sink = idx;
}

// ============================================================================
// STAGE 1: EXACT P=128 POOL LOCK + A=48/49 + B=32 KNIFE-EDGE
// ============================================================================
static void run_pool_impl() {
    CU_CHECK(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    CU_CHECK(cuDeviceGet(&dev, 0));
    CU_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU_CHECK(cuCtxSetCurrent(ctx));

    int num_sms = 0;
    CU_CHECK(cuDeviceGetAttribute(&num_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    printf("[POOL] device num_sms=%d\n", num_sms);

    // 1a. Exact P=128 sweep
    const char* ids[] = {
        "CAD_PLAIN_0x00", "CAD_PLAIN_0x0A", "CAD_PLAIN_0x0B",
        "CAD_PLAIN_0x20", "CAD_PLAIN_0x2A", "CAD_PLAIN_0x2B",
        "CAD_PLAIN_0x30", "CAD_PLAIN_0x31", "CAD_PLAIN_0x40", "CAD_PLAIN_0x80",
    };
    const int bps = 16;
    const int grid = bps * num_sms;
    CUdeviceptr d_rec = 0;
    CU_CHECK(cuMemAlloc(&d_rec, grid * sizeof(ClkRec)));
    std::vector<ClkRec> h_rec(grid);

    FILE* f = open_file(out_path("pool_lock.csv").c_str(), "w");
    fprintf(f, "id,vrc_dec,vrc_hex,expected_cap,occ_api,max_live_per_sm,span_us\n");

    for (const char* id : ids) {
        const P2Cubin* tc = find_p2_cubin(id);
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        CU_CHECK(cuModuleLoadData(&mod, tc->data));
        CU_CHECK(cuModuleGetFunction(&fn, mod, tc->kernel));
        int occ = -1;
        CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 32, 0));

        // Warmup + timed run
        for (int rep = -1; rep < 2; ++rep) {
            unsigned long long hold = (rep < 0) ? 10'000ull : 500'000ull;
            int arm = 0;
            void* dp = reinterpret_cast<void*>(d_rec);
            void* args[] = { &dp, &hold, &arm };
            CU_CHECK(cuMemsetD8(d_rec, 0, grid * sizeof(ClkRec)));
            CU_CHECK(cuLaunchKernel(fn, grid, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
            CU_CHECK(cuCtxSynchronize());
            if (rep < 0) continue;
            CU_CHECK(cuMemcpyDtoH(h_rec.data(), d_rec, grid * sizeof(ClkRec)));
            unsigned long long t0 = ~0ull, t1 = 0;
            for (const auto& r : h_rec) { t0 = std::min(t0, r.gt_pre); t1 = std::max(t1, r.gt_exit); }
            long long pairs = 0; int max_live = 0;
            overlap_stats_generic(h_rec, clk_start, clk_end, pairs, max_live);
            int exp_cap = (tc->new_vrc == 0) ? 32 : std::min(32, 128 / tc->new_vrc);
            if (rep == 0) {
                printf("[POOL] %-15s VRC=%3d (0x%02x) exp=%2d occ_api=%2d max_live=%2d span=%7.1f us\n",
                       tc->id, tc->new_vrc, tc->new_vrc, exp_cap, occ, max_live, (t1 - t0) / 1e3);
            }
            fprintf(f, "%s,%d,0x%02x,%d,%d,%d,%.3f\n",
                    tc->id, tc->new_vrc, tc->new_vrc, exp_cap, occ, max_live, (t1 - t0) / 1e3);
        }
        CU_CHECK(cuModuleUnload(mod));
    }
    fclose(f);

    // 1b. Cross-kernel additive knife-edge: A=48 vs A=49 (grid=2*148) + high-prio B=32 / B=0 (grid=148)
    int least = 0, greatest = 0;
    CU_CHECK(cuCtxGetStreamPriorityRange(&least, &greatest));
    CUstream s_low = nullptr, s_high = nullptr;
    CU_CHECK(cuStreamCreateWithPriority(&s_low,  CU_STREAM_NON_BLOCKING, least));
    CU_CHECK(cuStreamCreateWithPriority(&s_high, CU_STREAM_NON_BLOCKING, greatest));

    CUdeviceptr d_a = 0, d_b = 0;
    const int ga = 2 * num_sms, gb = num_sms;
    CU_CHECK(cuMemAlloc(&d_a, ga * sizeof(ClkRec)));
    CU_CHECK(cuMemAlloc(&d_b, gb * sizeof(ClkRec)));
    std::vector<ClkRec> h_a(ga), h_b(gb);

    struct KnifeCase { const char* name; const char* idA; const char* idB; };
    const KnifeCase kcases[] = {
        {"A48_x2_plus_B32", "CAD_PLAIN_0x30", "CAD_PLAIN_0x20"},
        {"A49_x2_plus_B32", "CAD_PLAIN_0x31", "CAD_PLAIN_0x20"},
        {"A49_x2_plus_B00", "CAD_PLAIN_0x31", "CAD_PLAIN_0x00"},
    };
    FILE* kf = open_file(out_path("pool_knife_edge.csv").c_str(), "w");
    fprintf(kf, "scenario,rep,a_vrc,b_vrc,a_sms_full2,b_coresident,b_total,med_Bpre_minus_Aend_us\n");

    for (const auto& kc : kcases) {
        const P2Cubin* ca = find_p2_cubin(kc.idA);
        const P2Cubin* cb = find_p2_cubin(kc.idB);
        CUmodule ma = nullptr, mb = nullptr;
        CUfunction fa = nullptr, fb = nullptr;
        CU_CHECK(cuModuleLoadData(&ma, ca->data));
        CU_CHECK(cuModuleGetFunction(&fa, ma, ca->kernel));
        CU_CHECK(cuModuleLoadData(&mb, cb->data));
        CU_CHECK(cuModuleGetFunction(&fb, mb, cb->kernel));

        // Warmup
        unsigned long long wh = 10'000ull; int arm = 0;
        void *dpa = reinterpret_cast<void*>(d_a), *dpb = reinterpret_cast<void*>(d_b);
        void *aa[] = { &dpa, &wh, &arm }, *ab[] = { &dpb, &wh, &arm };
        CU_CHECK(cuLaunchKernel(fa, ga, 1, 1, 32, 1, 1, 0, s_low, aa, nullptr));
        CU_CHECK(cuLaunchKernel(fb, gb, 1, 1, 32, 1, 1, 0, s_high, ab, nullptr));
        CU_CHECK(cuCtxSynchronize());

        for (int rep = 0; rep < 3; ++rep) {
            CU_CHECK(cuMemsetD8(d_a, 0, ga * sizeof(ClkRec)));
            CU_CHECK(cuMemsetD8(d_b, 0, gb * sizeof(ClkRec)));
            CU_CHECK(cuCtxSynchronize());

            unsigned long long ha = 4'000'000ull, hb = 500'000ull;
            void *args_a[] = { &dpa, &ha, &arm };
            void *args_b[] = { &dpb, &hb, &arm };
            CU_CHECK(cuLaunchKernel(fa, ga, 1, 1, 32, 1, 1, 0, s_low, args_a, nullptr));
            spin_host_us(500);
            CU_CHECK(cuLaunchKernel(fb, gb, 1, 1, 32, 1, 1, 0, s_high, args_b, nullptr));
            CU_CHECK(cuCtxSynchronize());

            CU_CHECK(cuMemcpyDtoH(h_a.data(), d_a, ga * sizeof(ClkRec)));
            CU_CHECK(cuMemcpyDtoH(h_b.data(), d_b, gb * sizeof(ClkRec)));

            std::map<uint32_t, std::pair<unsigned long long, unsigned long long>> awin;
            std::map<uint32_t, int> acnt;
            for (const auto& r : h_a) {
                acnt[r.smid]++;
                auto it = awin.find(r.smid);
                if (it == awin.end()) awin[r.smid] = {r.gt_pre, r.gt_exit};
                else {
                    it->second.first  = std::min(it->second.first, r.gt_pre);
                    it->second.second = std::max(it->second.second, r.gt_exit);
                }
            }
            int full2 = 0;
            for (auto& [sm, c] : acnt) if (c == 2) ++full2;
            int cores = 0;
            std::vector<double> deltas;
            for (const auto& r : h_b) {
                auto it = awin.find(r.smid);
                if (it == awin.end()) continue;
                deltas.push_back(double((long long)(r.gt_pre - it->second.second)) / 1e3);
                if (r.gt_pre < it->second.second && it->second.first < r.gt_exit) ++cores;
            }
            double md = median(deltas);
            printf("[KNIFE] %-18s rep=%d A_full2=%3d/%d B_cores=%3d/%d med(B_pre-A_end)=%+8.1f us\n",
                   kc.name, rep, full2, num_sms, cores, gb, md);
            fprintf(kf, "%s,%d,%d,%d,%d,%d,%d,%.3f\n",
                    kc.name, rep, ca->new_vrc, cb->new_vrc, full2, cores, gb, md);
        }
        CU_CHECK(cuModuleUnload(ma));
        CU_CHECK(cuModuleUnload(mb));
    }
    fclose(kf);
    CU_CHECK(cuStreamDestroy(s_low));
    CU_CHECK(cuStreamDestroy(s_high));
    CU_CHECK(cuMemFree(d_a));
    CU_CHECK(cuMemFree(d_b));
    CU_CHECK(cuMemFree(d_rec));
    CU_CHECK(cuDevicePrimaryCtxRelease(dev));
}

// ============================================================================
// STAGE 2: SM BIMODALITY / CADENCE WITH clock64() + CLOCK CONTROL + 3 PROCS
// ============================================================================
struct CadSummary {
    int n_fast = 0, n_slow = 0, mixed_tpcs = 0;
    double fast_wait_ns = 0, slow_wait_ns = 0;
    double fast_wait_clk = 0, slow_wait_clk = 0;
    double fast_gap_ns = 0, slow_gap_ns = 0;
    double fast_gap_clk = 0, slow_gap_clk = 0;
    double sm_side_ns = 0, sm_side_clk = 0;
    double fast_mhz = 0, slow_mhz = 0;
    std::vector<int> fast_map;  // size num_sms: 1=fast, 0=slow, -1=unknown
};

static CadSummary analyze_cadence(const std::vector<ClkRec>& rec, int num_sms, bool use_rel) {
    CadSummary out;
    out.fast_map.assign(num_sms, -1);

    std::map<uint32_t, std::vector<const ClkRec*>> by_sm;
    for (const auto& r : rec) by_sm[r.smid].push_back(&r);

    std::vector<double> per_sm_wait_clk(num_sms, -1.0);
    std::vector<double> per_sm_wait_ns(num_sms, -1.0);
    std::vector<double> per_sm_gap_clk(num_sms, -1.0);
    std::vector<double> per_sm_gap_ns(num_sms, -1.0);
    std::vector<double> per_sm_mhz(num_sms, -1.0);
    std::vector<double> all_sm_ns, all_sm_clk;

    for (auto& [sm, list] : by_sm) {
        std::sort(list.begin(), list.end(),
                  [](const ClkRec* a, const ClkRec* b) { return a->clk_pre < b->clk_pre; });
        std::vector<double> w_ns, w_clk, g_ns, g_clk, mhz;
        for (size_t i = 0; i < list.size(); ++i) {
            const ClkRec* r = list[i];
            if (r->gt_exit > r->gt_pre + 50'000ull) {
                mhz.push_back(1000.0 * double(r->clk_exit - r->clk_pre) / double(r->gt_exit - r->gt_pre));
            }
            if (use_rel && r->gt_rel > 0) {
                all_sm_ns.push_back(double(r->gt_rel - r->gt_pre));
                all_sm_clk.push_back(double(r->clk_rel - r->clk_pre));
            }
            if (i > 0) {
                const ClkRec* p = list[i - 1];
                g_ns.push_back(double(r->gt_pre - p->gt_pre));
                g_clk.push_back(double(r->clk_pre - p->clk_pre));
                unsigned long long prev_gt  = use_rel ? p->gt_rel  : p->gt_exit;
                unsigned long long prev_clk = use_rel ? p->clk_rel : p->clk_exit;
                if (prev_gt > 0 && r->clk_pre >= prev_clk) {
                    w_ns.push_back(double(r->gt_pre - prev_gt));
                    w_clk.push_back(double(r->clk_pre - prev_clk));
                }
            }
        }
        if (sm < uint32_t(num_sms)) {
            if (!w_clk.empty()) {
                per_sm_wait_clk[sm] = median(w_clk);
                per_sm_wait_ns[sm]  = median(w_ns);
            }
            if (!g_clk.empty()) {
                per_sm_gap_clk[sm] = median(g_clk);
                per_sm_gap_ns[sm]  = median(g_ns);
            }
            if (!mhz.empty()) per_sm_mhz[sm] = median(mhz);
        }
    }

    // Split bimodal wait_clk using midpoint of 10th and 90th percentile (robust to outliers)
    std::vector<double> valid_w;
    for (double v : per_sm_wait_clk) if (v > 0) valid_w.push_back(v);
    if (valid_w.size() >= 10) {
        std::sort(valid_w.begin(), valid_w.end());
        double lo = valid_w[valid_w.size() / 10];
        double hi = valid_w[(valid_w.size() * 9) / 10];
        double thr = 0.5 * (lo + hi);
        std::vector<double> fw_ns, sw_ns, fw_clk, sw_clk, fg_ns, sg_ns, fg_clk, sg_clk, fmhz, smhz;
        for (int s = 0; s < num_sms; ++s) {
            if (per_sm_wait_clk[s] <= 0) continue;
            bool is_fast = (per_sm_wait_clk[s] < thr);
            out.fast_map[s] = is_fast ? 1 : 0;
            if (is_fast) {
                ++out.n_fast;
                fw_ns.push_back(per_sm_wait_ns[s]); fw_clk.push_back(per_sm_wait_clk[s]);
                fg_ns.push_back(per_sm_gap_ns[s]);  fg_clk.push_back(per_sm_gap_clk[s]);
                if (per_sm_mhz[s] > 0) fmhz.push_back(per_sm_mhz[s]);
            } else {
                ++out.n_slow;
                sw_ns.push_back(per_sm_wait_ns[s]); sw_clk.push_back(per_sm_wait_clk[s]);
                sg_ns.push_back(per_sm_gap_ns[s]);  sg_clk.push_back(per_sm_gap_clk[s]);
                if (per_sm_mhz[s] > 0) smhz.push_back(per_sm_mhz[s]);
            }
        }
        for (int tpc = 0; tpc < num_sms / 2; ++tpc) {
            int a = out.fast_map[2 * tpc], b = out.fast_map[2 * tpc + 1];
            if (a >= 0 && b >= 0 && a != b) ++out.mixed_tpcs;
        }
        out.fast_wait_ns  = median(fw_ns);  out.slow_wait_ns  = median(sw_ns);
        out.fast_wait_clk = median(fw_clk); out.slow_wait_clk = median(sw_clk);
        out.fast_gap_ns   = median(fg_ns);  out.slow_gap_ns   = median(sg_ns);
        out.fast_gap_clk  = median(fg_clk); out.slow_gap_clk  = median(sg_clk);
        out.fast_mhz      = median(fmhz);   out.slow_mhz      = median(smhz);
    }
    out.sm_side_ns  = median(all_sm_ns);
    out.sm_side_clk = median(all_sm_clk);
    return out;
}

static double map_agreement(const std::vector<int>& a, const std::vector<int>& b) {
    int same = 0, tot = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        if (a[i] >= 0 && b[i] >= 0) { ++tot; if (a[i] == b[i]) ++same; }
    }
    return tot ? double(same) / tot : -1.0;
}

static void run_cadence_sweep_in_ctx(const char* clock_tag, FILE* fsum, FILE* fraw, bool dump_raw,
                                     std::vector<int>& ref_fast_map) {
    CUDA_CHECK(cudaFree(0));  // ensure primary CUDA context is active before Driver API calls
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));

    // Also load patched cubins into current primary context
    CUmodule m_rel80 = nullptr, m_pln80 = nullptr, m_pln40 = nullptr, m_pln00 = nullptr;
    CUfunction f_rel80 = nullptr, f_pln80 = nullptr, f_pln40 = nullptr, f_pln00 = nullptr;
    CU_CHECK(cuModuleLoadData(&m_rel80, find_p2_cubin("CAD_RELONLY_0x80")->data));
    CU_CHECK(cuModuleGetFunction(&f_rel80, m_rel80, "k_cad_relonly_clk"));
    CU_CHECK(cuModuleLoadData(&m_pln80, find_p2_cubin("CAD_PLAIN_0x80")->data));
    CU_CHECK(cuModuleGetFunction(&f_pln80, m_pln80, "k_cad_plain_clk"));
    CU_CHECK(cuModuleLoadData(&m_pln40, find_p2_cubin("CAD_PLAIN_0x40")->data));
    CU_CHECK(cuModuleGetFunction(&f_pln40, m_pln40, "k_cad_plain_clk"));
    CU_CHECK(cuModuleLoadData(&m_pln00, find_p2_cubin("CAD_PLAIN_0x00")->data));
    CU_CHECK(cuModuleGetFunction(&f_pln00, m_pln00, "k_cad_plain_clk"));

    const int max_grid = 10 * num_sms;
    ClkRec* d_rec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rec, max_grid * sizeof(ClkRec)));
    std::vector<ClkRec> h_rec(max_grid);

    struct CadCase {
        const char* name;
        int kind; // 0=EARLY_32, 1=DORMANT_REL, 2=PATCH_RELONLY_0x80, 3=PATCH_PLAIN_0x80, 4=PATCH_PLAIN_0x40, 5=PLAIN_0x00
        int grid;
        unsigned long long hold_ns;
        bool use_rel;
    };
    const CadCase cases[] = {
        {"EARLY_32_G1480",         0, 10 * num_sms, 500'000ull, true},
        {"DORMANT_REL_G1480",      1, 10 * num_sms, 500'000ull, true},
        {"PATCH_RELONLY_0x80",     2, 10 * num_sms, 500'000ull, true},
        {"PATCH_PLAIN_0x80_H0",    3, 10 * num_sms,       0ull, false},
        {"PATCH_PLAIN_0x40_H0",    4, 10 * num_sms,       0ull, false},
        {"EARLY_32_G768_W1000",    0, 768,        1'000'000ull, true},
        {"PLAIN_0x00_G148",        5, num_sms,      200'000ull, false},
    };

    auto launch_one = [&](const CadCase& c, unsigned long long hold_ns) {
        int arm = 0;
        void* dp = reinterpret_cast<void*>(d_rec);
        void* args[] = { &dp, &hold_ns, &arm };
        if (c.kind == 0) k_cad_early_clk<32><<<c.grid, 32>>>(d_rec, hold_ns, 0);
        else if (c.kind == 1) k_cad_dormant_rel_clk<<<c.grid, 32>>>(d_rec, hold_ns, 0);
        else if (c.kind == 2) CU_CHECK(cuLaunchKernel(f_rel80, c.grid, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
        else if (c.kind == 3) CU_CHECK(cuLaunchKernel(f_pln80, c.grid, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
        else if (c.kind == 4) CU_CHECK(cuLaunchKernel(f_pln40, c.grid, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
        else if (c.kind == 5) CU_CHECK(cuLaunchKernel(f_pln00, c.grid, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    for (const auto& c : cases) {
        // Warmup once (skip warmup if cold_idle and first kernel so we see cold clock too!)
        if (std::strcmp(clock_tag, "cold_idle") != 0) {
            launch_one(c, 5'000ull);
        }
        int reps = (c.kind == 5) ? 2 : 3;
        for (int rep = 0; rep < reps; ++rep) {
            CUDA_CHECK(cudaMemset(d_rec, 0, c.grid * sizeof(ClkRec)));
            launch_one(c, c.hold_ns);
            CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, c.grid * sizeof(ClkRec), cudaMemcpyDeviceToHost));
            std::vector<ClkRec> sub(h_rec.begin(), h_rec.begin() + c.grid);

            CadSummary cs = analyze_cadence(sub, num_sms, c.use_rel);
            if (ref_fast_map.empty() && c.kind == 0 && rep == 0) {
                ref_fast_map = cs.fast_map;
            }
            double agree = ref_fast_map.empty() ? -1.0 : map_agreement(ref_fast_map, cs.fast_map);
            if (rep == 0) {
                printf("[CAD %-10s] %-20s f/s=%2d/%2d mixTPC=%d | MHz=%.0f/%.0f | sm=%.0fns(%.0fclk) | wait=%.0f/%.0fns (%.0f/%.0fclk) | gap=%.0f/%.0fns (%.0f/%.0fclk) | agr=%.3f\n",
                       clock_tag, c.name, cs.n_fast, cs.n_slow, cs.mixed_tpcs,
                       cs.fast_mhz, cs.slow_mhz,
                       cs.sm_side_ns, cs.sm_side_clk,
                       cs.fast_wait_ns, cs.slow_wait_ns, cs.fast_wait_clk, cs.slow_wait_clk,
                       cs.fast_gap_ns, cs.slow_gap_ns, cs.fast_gap_clk, cs.slow_gap_clk,
                       agree);
            }
            fprintf(fsum, "%s,%s,%d,%d,%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.4f\n",
                    clock_tag, c.name, c.grid, rep, cs.n_fast, cs.n_slow, cs.mixed_tpcs,
                    cs.fast_mhz, cs.slow_mhz, cs.sm_side_ns, cs.sm_side_clk,
                    cs.fast_wait_ns, cs.slow_wait_ns, cs.fast_wait_clk, cs.slow_wait_clk,
                    cs.fast_gap_ns, cs.slow_gap_ns, cs.fast_gap_clk, cs.slow_gap_clk, agree);

            if (dump_raw && rep == 0 && fraw) {
                unsigned long long gt0 = ~0ull;
                for (const auto& r : sub) gt0 = std::min(gt0, r.gt_pre);
                for (int b = 0; b < c.grid; ++b) {
                    const auto& r = sub[b];
                    fprintf(fraw, "%s,%s,%d,%u,%llu,%lld,%llu,%llu,%llu,%llu,%llu\n",
                            clock_tag, c.name, b, r.smid,
                            r.gt_pre - gt0,
                            r.gt_rel ? (long long)(r.gt_rel - gt0) : -1LL,
                            r.gt_exit - gt0,
                            r.clk_pre, r.clk_alloc, r.clk_rel, r.clk_exit);
                }
            }
        }
    }

    CU_CHECK(cuModuleUnload(m_rel80));
    CU_CHECK(cuModuleUnload(m_pln80));
    CU_CHECK(cuModuleUnload(m_pln40));
    CU_CHECK(cuModuleUnload(m_pln00));
    CUDA_CHECK(cudaFree(d_rec));
}

static void stage_cadence() {
    printf("\n==================== STAGE 2: SM BIMODALITY & clock64() CADENCE ====================\n");
    printf("[CAD] Querying nvidia-smi clocks & capabilities:\n");
    std::fflush(stdout);
    int rc_q = system("nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks.gr,clocks.mem,pstate,temperature.gpu,power.draw --format=csv");
    (void)rc_q;
    int rc_lgc = system("nvidia-smi -lgc 1005,1005 2>&1");
    bool can_lock = (rc_lgc == 0);
    printf("[CAD] nvidia-smi -lgc supported = %s (rc=%d)\n", can_lock ? "YES" : "NO", rc_lgc);
    if (can_lock) {
        int rc_r = system("nvidia-smi -rgc >/dev/null 2>&1");
        (void)rc_r;
    }

    const std::string sum_path = out_path("cadence_summary.csv");
    const std::string raw_path = out_path("cadence_raw.csv");
    {
        FILE* f = open_file(sum_path.c_str(), "w");
        fprintf(f, "clock_state,variant,grid,rep,n_fast,n_slow,mixed_tpcs,fast_mhz,slow_mhz,sm_side_ns,sm_side_clk,fast_wait_ns,slow_wait_ns,fast_wait_clk,slow_wait_clk,fast_gap_ns,slow_gap_ns,fast_gap_clk,slow_gap_clk,agree_ref\n");
        fclose(f);
        FILE* fr = open_file(raw_path.c_str(), "w");
        fprintf(fr, "clock_state,variant,block,smid,gt_pre,gt_rel,gt_exit,clk_pre,clk_alloc,clk_rel,clk_exit\n");
        fclose(fr);
    }

    if (can_lock) {
        const int freqs[] = {1005, 1410, 1800};
        for (int f_mhz : freqs) {
            char cmd[128], tag[32];
            snprintf(cmd, sizeof(cmd), "nvidia-smi -lgc %d,%d >/dev/null 2>&1", f_mhz, f_mhz);
            snprintf(tag, sizeof(tag), "lock_%dMHz", f_mhz);
            int r = system(cmd);
            printf("[CAD] Locked SM clock to %d MHz (rc=%d)\n", f_mhz, r);
            run_isolated(tag, 30, [&] {
                FILE* fs = open_file(sum_path.c_str(), "a");
                FILE* fr = open_file(raw_path.c_str(), "a");
                std::vector<int> ref;
                run_cadence_sweep_in_ctx(tag, fs, fr, (f_mhz == 1005 || f_mhz == 1800), ref);
                fclose(fs); fclose(fr);
            });
        }
        int rr = system("nvidia-smi -rgc >/dev/null 2>&1");
        (void)rr;
    } else {
        // Run cold_idle vs hot_boost in the same child so we also compare fast_map directly
        run_isolated("cadence_dvfs", 45, [&] {
            FILE* fs = open_file(sum_path.c_str(), "a");
            FILE* fr = open_file(raw_path.c_str(), "a");
            std::vector<int> ref;
            // Cold/idle first (after 1.5s sleep)
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            run_cadence_sweep_in_ctx("cold_idle", fs, fr, true, ref);

            // Now heavy FP32 FMA boost warmup across all SMs
            int num_sms = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
            float* d_tmp = nullptr;
            CUDA_CHECK(cudaMalloc(&d_tmp, 8 * num_sms * sizeof(float)));
            k_boost_warmup<<<8 * num_sms, 256>>>(d_tmp, 2'000'000);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(d_tmp));
            run_cadence_sweep_in_ctx("hot_boost", fs, fr, true, ref);
            fclose(fs); fclose(fr);
        });
    }

    // 2c. Cross-process stability test (3 fresh forked CUDA processes on same physical B200)
    const std::string proc_path = out_path("cadence_procs.csv");
    {
        FILE* fp = open_file(proc_path.c_str(), "w");
        fprintf(fp, "proc_id,smid,med_wait_ns,med_wait_clk,med_gap_ns,med_gap_clk,sm_mhz,fast,first_block\n");
        fclose(fp);
    }
    for (int p = 0; p < 3; ++p) {
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "cad_proc_%d", p);
        run_isolated(lbl, 25, [&] {
            int num_sms = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
            const int grid = 10 * num_sms;
            ClkRec* d_rec = nullptr;
            CUDA_CHECK(cudaMalloc(&d_rec, grid * sizeof(ClkRec)));
            std::vector<ClkRec> h_rec(grid);
            k_cad_dormant_rel_clk<<<grid, 32>>>(d_rec, 10'000ull, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemset(d_rec, 0, grid * sizeof(ClkRec)));
            k_cad_dormant_rel_clk<<<grid, 32>>>(d_rec, 300'000ull, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, grid * sizeof(ClkRec), cudaMemcpyDeviceToHost));

            CadSummary cs = analyze_cadence(h_rec, num_sms, true);
            printf("[CAD-PROC %d] f/s=%2d/%2d mixTPC=%d MHz=%.0f/%.0f wait=%.0f/%.0fns (%.0f/%.0fclk)\n",
                   p, cs.n_fast, cs.n_slow, cs.mixed_tpcs, cs.fast_mhz, cs.slow_mhz,
                   cs.fast_wait_ns, cs.slow_wait_ns, cs.fast_wait_clk, cs.slow_wait_clk);

            // Compute per-SM details for CSV
            std::map<uint32_t, std::vector<std::pair<int, const ClkRec*>>> by_sm;
            for (int b = 0; b < grid; ++b) by_sm[h_rec[b].smid].push_back({b, &h_rec[b]});
            FILE* fp = open_file(proc_path.c_str(), "a");
            for (int sm = 0; sm < num_sms; ++sm) {
                auto& list = by_sm[sm];
                std::sort(list.begin(), list.end(),
                          [](auto& a, auto& b) { return a.second->clk_pre < b.second->clk_pre; });
                std::vector<double> w_ns, w_clk, g_ns, g_clk, mhz;
                int first_blk = list.empty() ? -1 : list[0].first;
                for (size_t i = 0; i < list.size(); ++i) {
                    const ClkRec* r = list[i].second;
                    if (r->gt_exit > r->gt_pre + 50'000ull)
                        mhz.push_back(1000.0 * double(r->clk_exit - r->clk_pre) / double(r->gt_exit - r->gt_pre));
                    if (i > 0) {
                        const ClkRec* pr = list[i - 1].second;
                        g_ns.push_back(double(r->gt_pre - pr->gt_pre));
                        g_clk.push_back(double(r->clk_pre - pr->clk_pre));
                        w_ns.push_back(double(r->gt_pre - pr->gt_rel));
                        w_clk.push_back(double(r->clk_pre - pr->clk_rel));
                    }
                }
                fprintf(fp, "%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d\n",
                        p, sm, median(w_ns), median(w_clk), median(g_ns), median(g_clk),
                        median(mhz), cs.fast_map[sm], first_blk);
            }
            fclose(fp);
            CUDA_CHECK(cudaFree(d_rec));
        });
    }

    // 2d. Direct Die-0 vs Die-1 (NV-HBI) ping-pong topology probe across ALL 148 SMs!
    run_isolated("die_ping", 30, [&] {
        CUDA_CHECK(cudaFree(0));
        int num_sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));

        // First grab this process's fast_map via DORMANT_REL
        const int grid = 10 * num_sms;
        ClkRec* d_rec = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rec, grid * sizeof(ClkRec)));
        std::vector<ClkRec> h_rec(grid);
        k_cad_dormant_rel_clk<<<grid, 32>>>(d_rec, 10'000ull, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        k_cad_dormant_rel_clk<<<grid, 32>>>(d_rec, 200'000ull, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, grid * sizeof(ClkRec), cudaMemcpyDeviceToHost));
        CadSummary cs = analyze_cadence(h_rec, num_sms, true);
        CUDA_CHECK(cudaFree(d_rec));

        // Pick one anchor fast SM and one anchor slow SM
        int anchor_fast = -1, anchor_slow = -1;
        for (int s = 0; s < num_sms; ++s) {
            if (anchor_fast < 0 && cs.fast_map[s] == 1) anchor_fast = s;
            if (anchor_slow < 0 && cs.fast_map[s] == 0) anchor_slow = s;
        }
        printf("\n--- [DIE-PING] Cross-SM Ping-Pong RTT vs fast/slow map (anchor_fast=SM %d, anchor_slow=SM %d) ---\n",
               anchor_fast, anchor_slow);

        uint32_t* d_flag = nullptr;
        unsigned long long* d_clk = nullptr;
        int* d_ok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_flag, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_clk, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_ok, sizeof(int)));

        auto measure_rtt = [&](int a, int b) -> double {
            if (a == b) return 0.0;
            const int rounds = 64;
            CUDA_CHECK(cudaMemset(d_flag, 0, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_clk,  0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_ok,   0, sizeof(int)));
            k_die_ping<<<num_sms, 32>>>(d_flag, uint32_t(a), uint32_t(b), rounds, d_clk, d_ok);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            unsigned long long clk = 0; int ok = 0;
            CUDA_CHECK(cudaMemcpy(&clk, d_clk, sizeof(clk), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&ok,  d_ok,  sizeof(ok),  cudaMemcpyDeviceToHost));
            return ok ? double(clk) / rounds : -1.0;
        };

        FILE* fd = open_file(out_path("cadence_die_ping.csv").c_str(), "w");
        fprintf(fd, "smid,fast,rtt_to_fast_anchor_clk,rtt_to_slow_anchor_clk\n");
        std::vector<double> ff, fs_v, sf, ss;
        for (int s = 0; s < num_sms; ++s) {
            double r_f = measure_rtt(anchor_fast, s);
            double r_s = measure_rtt(anchor_slow, s);
            fprintf(fd, "%d,%d,%.1f,%.1f\n", s, cs.fast_map[s], r_f, r_s);
            if (cs.fast_map[s] == 1) {
                if (r_f > 0) ff.push_back(r_f);
                if (r_s > 0) fs_v.push_back(r_s);
            } else if (cs.fast_map[s] == 0) {
                if (r_f > 0) sf.push_back(r_f);
                if (r_s > 0) ss.push_back(r_s);
            }
        }
        fclose(fd);
        printf("[DIE-PING] median RTT (cycles): fast<->fast=%.1f | slow<->slow=%.1f | fast<->slow=%.1f | slow<->fast=%.1f\n",
               median(ff), median(ss), median(fs_v), median(sf));
        CUDA_CHECK(cudaFree(d_flag));
        CUDA_CHECK(cudaFree(d_clk));
        CUDA_CHECK(cudaFree(d_ok));
    });
}

// ============================================================================
// STAGE 3: PDL x VRC COMPLETE MATRIX
// ============================================================================
struct PdlMetrics {
    double a_span_us = 0, a_last_disp_us = 0, a_first_trig_us = 0, a_last_trig_us = 0;
    double b_first_start_us = 0, b_med_start_minus_Aend_us = 0, b_med_postwait_minus_Aend_us = 0;
    double b_minus_Alast_disp_us = 0, b_minus_Alast_trig_us = 0;
    int b_coresident_ctas = 0, b_total_ctas = 0, b_max_live_during_A = 0, a_max_live = 0;
};

static PdlMetrics compute_pdl_metrics(const std::vector<PdlRec>& ha, const std::vector<PdlRec>& hb) {
    PdlMetrics m;
    m.b_total_ctas = int(hb.size());
    unsigned long long t0 = ~0ull, a_end = 0, a_last_d = 0, a_ft = ~0ull, a_lt = 0, b_fs = ~0ull;
    std::map<uint32_t, std::pair<unsigned long long, unsigned long long>> awin;

    for (const auto& r : ha) {
        t0 = std::min(t0, r.t_pre);
        a_end = std::max(a_end, r.t_exit);
        a_last_d = std::max(a_last_d, r.t_pre);
        if (r.t_mid > 0) {
            a_ft = std::min(a_ft, r.t_mid);
            a_lt = std::max(a_lt, r.t_mid);
        }
        auto it = awin.find(r.smid);
        if (it == awin.end()) awin[r.smid] = {r.t_pre, r.t_exit};
        else {
            it->second.first  = std::min(it->second.first, r.t_pre);
            it->second.second = std::max(it->second.second, r.t_exit);
        }
    }
    for (const auto& r : hb) {
        t0 = std::min(t0, r.t_pre);
        b_fs = std::min(b_fs, r.t_pre);
    }

    long long apairs = 0;
    overlap_stats_generic(ha, pdl_start, pdl_end, apairs, m.a_max_live);

    std::vector<double> d_pre, d_wait;
    std::map<uint32_t, int> cores_per_sm;
    for (const auto& r : hb) {
        auto it = awin.find(r.smid);
        if (it == awin.end()) continue;
        d_pre.push_back(double((long long)(r.t_pre - it->second.second)) / 1e3);
        if (r.t_mid > 0) d_wait.push_back(double((long long)(r.t_mid - it->second.second)) / 1e3);
        if (r.t_pre < it->second.second && it->second.first < r.t_exit) {
            ++m.b_coresident_ctas;
            cores_per_sm[r.smid]++;
        }
    }
    for (auto& [sm, c] : cores_per_sm) m.b_max_live_during_A = std::max(m.b_max_live_during_A, c);

    m.a_span_us = (a_end - t0) / 1e3;
    m.a_last_disp_us = (a_last_d - t0) / 1e3;
    m.a_first_trig_us = (a_ft == ~0ull) ? -1.0 : (a_ft - t0) / 1e3;
    m.a_last_trig_us  = (a_lt == 0) ? -1.0 : (a_lt - t0) / 1e3;
    m.b_first_start_us = (b_fs - t0) / 1e3;
    m.b_minus_Alast_disp_us = double((long long)(b_fs - a_last_d)) / 1e3;
    m.b_minus_Alast_trig_us = (a_lt == 0) ? 0.0 : double((long long)(b_fs - a_lt)) / 1e3;
    m.b_med_start_minus_Aend_us = median(d_pre);
    m.b_med_postwait_minus_Aend_us = d_wait.empty() ? 0.0 : median(d_wait);
    return m;
}

static void record_pdl_row(FILE* f, const char* group, const char* name, int rep, int ga, int gb, const PdlMetrics& m) {
    if (rep == 0) {
        printf("[PDL %-5s] %-32s A_live=%2d A_span=%6.1f A_lt=%6.1f B_fs=%6.1f | cores=%4d/%-4d (max/SM=%2d) | med(Bpre-Aend)=%+7.1f med(Bwait-Aend)=%+6.1f\n",
               group, name, m.a_max_live, m.a_span_us, m.a_last_trig_us, m.b_first_start_us,
               m.b_coresident_ctas, m.b_total_ctas, m.b_max_live_during_A,
               m.b_med_start_minus_Aend_us, m.b_med_postwait_minus_Aend_us);
    }
    fprintf(f, "%s,%s,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%.3f,%.3f\n",
            group, name, rep, ga, gb, m.a_max_live,
            m.a_span_us, m.a_last_disp_us, m.a_first_trig_us, m.a_last_trig_us,
            m.b_first_start_us, m.b_minus_Alast_disp_us,
            m.b_coresident_ctas, m.b_total_ctas, m.b_max_live_during_A,
            m.b_med_start_minus_Aend_us, m.b_med_postwait_minus_Aend_us);
}

static void launch_dep_rt_pdl(void (*fn)(PdlRec*, unsigned long long, int),
                              int grid, int block, cudaStream_t s, bool pdl_on,
                              PdlRec* d_b, unsigned long long body_ns, int do_wait) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid, 1, 1);
    cfg.blockDim = dim3(block, 1, 1);
    cfg.stream = s;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = pdl_on ? 1 : 0;
    cfg.attrs = &attr;
    cfg.numAttrs = pdl_on ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, d_b, body_ns, do_wait));
}

static void launch_cu_pdl(CUfunction fn, int grid, int block, CUstream s, bool pdl_on, void** args) {
    CUlaunchConfig cfg{};
    cfg.gridDimX = grid; cfg.gridDimY = 1; cfg.gridDimZ = 1;
    cfg.blockDimX = block; cfg.blockDimY = 1; cfg.blockDimZ = 1;
    cfg.sharedMemBytes = 0;
    cfg.hStream = s;
    CUlaunchAttribute attr{};
    attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attr.value.programmaticStreamSerializationAllowed = pdl_on ? 1 : 0;
    cfg.attrs = &attr;
    cfg.numAttrs = pdl_on ? 1 : 0;
    CU_CHECK(cuLaunchKernelEx(&cfg, fn, args, nullptr));
}

static void run_pdl_impl() {
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    int least = 0, greatest = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));

    cudaStream_t s_main, s_eq, s_hi;
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_main, cudaStreamNonBlocking, least));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_eq,   cudaStreamNonBlocking, least));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_hi,   cudaStreamNonBlocking, greatest));

    const int max_ga = 24 * num_sms;
    const int max_gb = 8 * num_sms;
    PdlRec *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, max_ga * sizeof(PdlRec)));
    CUDA_CHECK(cudaMalloc(&d_b, max_gb * sizeof(PdlRec)));
    CUDA_CHECK(cudaMalloc(&d_c, max_gb * sizeof(PdlRec)));

    FILE* f = open_file(out_path("pdl_results.csv").c_str(), "w");
    fprintf(f, "group,scenario,rep,ga,gb,a_max_live,a_span_us,a_last_disp_us,a_first_trig_us,a_last_trig_us,b_first_start_us,b_minus_alast_disp_us,b_coresident,b_total,b_max_live_during_A,med_Bpre_minus_Aend_us,med_Bwait_minus_Aend_us\n");

    const unsigned long long hold_a = 200'000ull;  // 200 us
    const unsigned long long hold_b =  20'000ull;  //  20 us
    const int reps = 3;

    // --- PART 3a: 1-wave NO_RELINQUISH vs EARLY_REL -> tcgen05 / plain ---
    printf("\n--- [PDL 3a] 1-Wave tcgen05 NO_RELINQUISH vs EARLY_REL (grid_A=%d, grid_B=%d) ---\n", num_sms, num_sms);
    struct TmemPdlCase {
        const char* name;
        void (*fnA)(PdlRec*, unsigned long long);
        void (*fnB)(PdlRec*, unsigned long long, int);
        bool pdl_on;
    };
    const TmemPdlCase tcases[] = {
        {"PLAIN_to_PLAIN_PDL_OFF",       k_pdl_prim_plain,            k_pdl_dep_plain,   false},
        {"PLAIN_to_PLAIN_PDL_ON",        k_pdl_prim_plain,            k_pdl_dep_plain,   true},
        {"NOREL512_to_TCGEN05_PDL",      k_pdl_prim_tmem<512, false>, k_pdl_dep_tmem<32>, true},
        {"NOREL32_to_TCGEN05_PDL",       k_pdl_prim_tmem<32,  false>, k_pdl_dep_tmem<32>, true},
        {"EARLYREL32_to_TCGEN05_PDL",    k_pdl_prim_tmem<32,  true>,  k_pdl_dep_tmem<32>, true},
        {"EARLYREL512_to_TCGEN05_PDL",   k_pdl_prim_tmem<512, true>,  k_pdl_dep_tmem<32>, true},
        {"NOREL512_to_PLAIN_PDL",        k_pdl_prim_tmem<512, false>, k_pdl_dep_plain,    true},
    };
    for (const auto& tc : tcases) {
        // Warmup
        tc.fnA<<<num_sms, 32, 0, s_main>>>(d_a, 5'000ull);
        launch_dep_rt_pdl(tc.fnB, num_sms, 32, s_main, tc.pdl_on, d_b, 5'000ull, tc.pdl_on ? 1 : 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<PdlRec> ha(num_sms), hb(num_sms);
        for (int rep = 0; rep < reps; ++rep) {
            CUDA_CHECK(cudaMemsetAsync(d_a, 0, num_sms * sizeof(PdlRec), s_main));
            CUDA_CHECK(cudaMemsetAsync(d_b, 0, num_sms * sizeof(PdlRec), s_main));
            CUDA_CHECK(cudaStreamSynchronize(s_main));

            tc.fnA<<<num_sms, 32, 0, s_main>>>(d_a, hold_a);
            launch_dep_rt_pdl(tc.fnB, num_sms, 32, s_main, tc.pdl_on, d_b, hold_b, tc.pdl_on ? 1 : 0);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(s_main));

            CUDA_CHECK(cudaMemcpy(ha.data(), d_a, num_sms * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb.data(), d_b, num_sms * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            PdlMetrics m = compute_pdl_metrics(ha, hb);
            record_pdl_row(f, "3a_1w", tc.name, rep, num_sms, num_sms, m);
        }
    }

    // --- PART 3b: VRC-capped A -> Uncharged B & Complementary VRC under PDL (128-thread kernels) ---
    printf("\n--- [PDL 3b] Capped A -> Uncharged B, Starvation Break, Complementary VRC ---\n");
    std::map<std::string, CUmodule> mods;
    std::map<std::string, CUfunction> fns;
    const char* p2_ids[] = {
        "PDL_PRIM_0x00", "PDL_PRIM_0x10", "PDL_PRIM_0x15", "PDL_PRIM_0x30", "PDL_PRIM_0x31", "PDL_PRIM_0x80",
        "PDL_DEP_0x00",  "PDL_DEP_0x01",  "PDL_DEP_0x03",  "PDL_DEP_0x20",  "PDL_DEP_0x80",
    };
    for (const char* id : p2_ids) {
        const P2Cubin* pc = find_p2_cubin(id);
        CUmodule mod = nullptr; CUfunction fn = nullptr;
        CU_CHECK(cuModuleLoadData(&mod, pc->data));
        CU_CHECK(cuModuleGetFunction(&fn, mod, pc->kernel));
        mods[id] = mod; fns[id] = fn;
    }

    struct VrcPdlCase {
        const char* name;
        const char* idA;
        int bpsA;
        const char* idB;
        int bpsB;
    };
    const VrcPdlCase vcases[] = {
        {"STARVE_UNCAPPED_A16_to_B00",   "PDL_PRIM_0x00", 16, "PDL_DEP_0x00", 4},
        {"CAPPED_A8_1W_to_B00",          "PDL_PRIM_0x10",  8, "PDL_DEP_0x00", 4},
        {"CAPPED_A6_1W_to_B00",          "PDL_PRIM_0x15",  6, "PDL_DEP_0x00", 4},
        {"COMP_A6_v21_to_B_v01",         "PDL_PRIM_0x15",  6, "PDL_DEP_0x01", 4},
        {"COMP_A6_v21_to_B_v03",         "PDL_PRIM_0x15",  6, "PDL_DEP_0x03", 4},
        {"KNIFE_PDL_A48_x2_to_B32",      "PDL_PRIM_0x30",  2, "PDL_DEP_0x20", 1},
        {"KNIFE_PDL_A49_x2_to_B32",      "PDL_PRIM_0x31",  2, "PDL_DEP_0x20", 1},
        {"MW_CAPPED_A8_2W_to_B00",       "PDL_PRIM_0x10", 16, "PDL_DEP_0x00", 4},
        {"MW_CAPPED_A6_2W_to_B00",       "PDL_PRIM_0x15", 12, "PDL_DEP_0x00", 4},
    };
    CUstream cu_s = reinterpret_cast<CUstream>(s_main);
    for (const auto& vc : vcases) {
        int ga = vc.bpsA * num_sms, gb = vc.bpsB * num_sms;
        CUfunction fa = fns[vc.idA], fb = fns[vc.idB];
        // Warmup
        unsigned long long pre0 = 0, w5 = 5'000ull; int trig = 1, wait1 = 1;
        void *dpa = d_a, *dpb = d_b;
        void *wa[] = { &dpa, &pre0, &w5, &trig };
        void *wb[] = { &dpb, &w5, &wait1 };
        launch_cu_pdl(fa, ga, 128, cu_s, false, wa);
        launch_cu_pdl(fb, gb, 128, cu_s, true,  wb);
        CUDA_CHECK(cudaStreamSynchronize(s_main));

        std::vector<PdlRec> ha(ga), hb(gb);
        for (int rep = 0; rep < reps; ++rep) {
            CUDA_CHECK(cudaMemsetAsync(d_a, 0, ga * sizeof(PdlRec), s_main));
            CUDA_CHECK(cudaMemsetAsync(d_b, 0, gb * sizeof(PdlRec), s_main));
            CUDA_CHECK(cudaStreamSynchronize(s_main));

            unsigned long long pre_ns = 0, post_ns = hold_a, b_ns = hold_b;
            void *aa[] = { &dpa, &pre_ns, &post_ns, &trig };
            void *ab[] = { &dpb, &b_ns, &wait1 };
            launch_cu_pdl(fa, ga, 128, cu_s, false, aa);
            launch_cu_pdl(fb, gb, 128, cu_s, true,  ab);
            CUDA_CHECK(cudaStreamSynchronize(s_main));

            CUDA_CHECK(cudaMemcpy(ha.data(), d_a, ga * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb.data(), d_b, gb * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            PdlMetrics m = compute_pdl_metrics(ha, hb);
            record_pdl_row(f, "3b_vrc", vc.name, rep, ga, gb, m);
        }
    }

    // 3-Stage Alternating Chain: Capped A (VRC=16, 8/SM) -> Uncharged B (VRC=0, 4/SM) -> Capped C (VRC=32, 1/SM)
    printf("\n--- [PDL 3b-chain] 3-Stage Alternating Chain: Capped A(8/SM) -> Uncharged B(4/SM) -> Capped C(1/SM) ---\n");
    {
        int ga = 8 * num_sms, gb = 4 * num_sms, gc = 1 * num_sms;
        CUfunction fa = fns["PDL_PRIM_0x10"];
        CUfunction fc = fns["PDL_DEP_0x20"];
        std::vector<PdlRec> ha(ga), hb(gb), hc(gc);
        for (int rep = -1; rep < reps; ++rep) {
            unsigned long long pre0 = 0, post_a = (rep < 0) ? 5'000ull : hold_a;
            unsigned long long body_b = (rep < 0) ? 5'000ull : hold_a;
            unsigned long long body_c = (rep < 0) ? 5'000ull : hold_b;
            int trig = 1, wait1 = 1;
            void *dpa = d_a, *dpc = d_c;
            void *aa[] = { &dpa, &pre0, &post_a, &trig };
            void *ac[] = { &dpc, &body_c, &wait1 };
            CUDA_CHECK(cudaMemsetAsync(d_a, 0, ga * sizeof(PdlRec), s_main));
            CUDA_CHECK(cudaMemsetAsync(d_b, 0, gb * sizeof(PdlRec), s_main));
            CUDA_CHECK(cudaMemsetAsync(d_c, 0, gc * sizeof(PdlRec), s_main));
            CUDA_CHECK(cudaStreamSynchronize(s_main));

            launch_cu_pdl(fa, ga, 128, cu_s, false, aa);
            {
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(gb, 1, 1); cfg.blockDim = dim3(128, 1, 1); cfg.stream = s_main;
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cfg.attrs = &attr; cfg.numAttrs = 1;
                CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_pdl_mid_uncharged_128, d_b, body_b));
            }
            launch_cu_pdl(fc, gc, 128, cu_s, true, ac);
            CUDA_CHECK(cudaStreamSynchronize(s_main));
            if (rep < 0) continue;

            CUDA_CHECK(cudaMemcpy(ha.data(), d_a, ga * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb.data(), d_b, gb * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hc.data(), d_c, gc * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            PdlMetrics mab = compute_pdl_metrics(ha, hb);
            PdlMetrics mbc = compute_pdl_metrics(hb, hc);
            record_pdl_row(f, "3b_ch", "CHAIN3_A8_to_B0", rep, ga, gb, mab);
            record_pdl_row(f, "3b_ch", "CHAIN3_B0_to_C32", rep, gb, gc, mbc);
        }
    }

    // --- PART 3c: Multi-Wave HOL x PDL (Does launch_dependents bypass GigaThread HOL?) ---
    printf("\n--- [PDL 3c] Multi-Wave HOL x PDL vs Equal-Prio / High-Prio 2nd Stream ---\n");
    int occ_smem = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_smem, k_pdl_prim_smem, 32, 0));
    const int waves = 4;
    struct HolPdlCase {
        const char* name;
        void (*fnA)(PdlRec*, unsigned long long);
        void (*fnB)(PdlRec*, unsigned long long, int);
        int ga;
        int gb;
        int mode; // 0=same-stream PDL, 1=2nd stream equal-prio (no PDL), 2=2nd stream high-prio (no PDL)
    };
    const HolPdlCase hcases[] = {
        {"MW4_NOREL32_same_PDL_B_PLAIN",    k_pdl_prim_tmem<32, false>, k_pdl_dep_plain,    waves * num_sms,            num_sms, 0},
        {"MW4_NOREL32_2str_EQ_B_PLAIN",     k_pdl_prim_tmem<32, false>, k_pdl_dep_plain,    waves * num_sms,            num_sms, 1},
        {"MW4_NOREL32_2str_HI_B_PLAIN",     k_pdl_prim_tmem<32, false>, k_pdl_dep_plain,    waves * num_sms,            num_sms, 2},
        {"MW4_SMEM_same_PDL_B_PLAIN",       k_pdl_prim_smem,            k_pdl_dep_plain,    waves * occ_smem * num_sms, num_sms, 0},
        {"MW4_EARLY32_same_PDL_B_PLAIN",    k_pdl_prim_tmem<32, true>,  k_pdl_dep_plain,    waves * num_sms,            num_sms, 0},
        {"MW4_EARLY32_same_PDL_B_TCGEN05",  k_pdl_prim_tmem<32, true>,  k_pdl_dep_tmem<32>, waves * num_sms,            num_sms, 0},
    };
    for (const auto& hc : hcases) {
        // Warmup
        hc.fnA<<<num_sms, 32, 0, s_main>>>(d_a, 5'000ull);
        launch_dep_rt_pdl(hc.fnB, num_sms, 32, s_main, hc.mode == 0, d_b, 5'000ull, hc.mode == 0 ? 1 : 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<PdlRec> ha(hc.ga), hb(hc.gb);
        for (int rep = 0; rep < reps; ++rep) {
            CUDA_CHECK(cudaMemsetAsync(d_a, 0, hc.ga * sizeof(PdlRec), s_main));
            CUDA_CHECK(cudaMemsetAsync(d_b, 0, hc.gb * sizeof(PdlRec), s_main));
            CUDA_CHECK(cudaDeviceSynchronize());

            if (hc.mode == 0) {
                hc.fnA<<<hc.ga, 32, 0, s_main>>>(d_a, hold_a);
                launch_dep_rt_pdl(hc.fnB, hc.gb, 32, s_main, true, d_b, hold_b, 1);
            } else {
                cudaStream_t sb = (hc.mode == 2) ? s_hi : s_eq;
                hc.fnA<<<hc.ga, 32, 0, s_main>>>(d_a, hold_a);
                spin_host_us(20);
                hc.fnB<<<hc.gb, 32, 0, sb>>>(d_b, hold_b, 0);
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemcpy(ha.data(), d_a, hc.ga * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb.data(), d_b, hc.gb * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            PdlMetrics m = compute_pdl_metrics(ha, hb);
            record_pdl_row(f, "3c_hol", hc.name, rep, hc.ga, hc.gb, m);
        }
    }

    for (auto& [k, mod] : mods) CU_CHECK(cuModuleUnload(mod));
    fclose(f);
    CUDA_CHECK(cudaStreamDestroy(s_main));
    CUDA_CHECK(cudaStreamDestroy(s_eq));
    CUDA_CHECK(cudaStreamDestroy(s_hi));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
}

// ============================================================================
// STAGE 4: U3 CARVEOUT REALITY CHECK ON B200 (+ ncu + L1 POINTER-CHASE KNEE)
// ============================================================================
struct U3Case {
    const char* tag;
    int carveout;   // -1 (default), 0 (MaxL1), 4, 8, 15, 29, 50, 100
    int s_pad;      // dynamic SMEM bytes
};

static const U3Case kU3Cases[] = {
    {"def_0K",     -1,      0},
    {"def_1K",     -1,   1024},
    {"def_3K",     -1,   3072},
    {"def_7K",     -1,   7168},
    {"def_15K",    -1,  15360},
    {"def_31K",    -1,  31744},
    {"def_47K",    -1,  48128},
    {"def_63K",    -1,  64512},
    {"def_95K",    -1,  97280},
    {"c0_0K",       0,      0},
    {"c0_1K",       0,   1024},
    {"c0_3K",       0,   3072},
    {"c0_7K",       0,   7168},
    {"c0_15K",      0,  15360},
    {"c0_31K",      0,  31744},
    {"c0_47K",      0,  48128},
    {"c0_63K",      0,  64512},
    {"c0_95K",      0,  97280},
    {"c4_1K",       4,   1024},
    {"c4_3K",       4,   3072},
    {"c8_3K",       8,   3072},
    {"c8_7K",       8,   7168},
    {"c15_7K",     15,   7168},
    {"c15_15K",    15,  15360},
    {"c29_15K",    29,  15360},
    {"c29_31K",    29,  31744},
    {"c100_0K",   100,      0},
    {"c100_3K",   100,   3072},
    {"c100_31K",  100,  31744},
    {"c100_63K",  100,  64512},
};

static void run_u3_ncu_child() {
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    PdlRec* d_rec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rec, 16 * num_sms * sizeof(PdlRec)));
    int max_optin = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));

    for (const auto& uc : kU3Cases) {
        CUDA_CHECK(cudaFuncSetAttribute(k_u3_probe, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        uc.s_pad > 48 * 1024 ? max_optin : 48 * 1024));
        CUDA_CHECK(cudaFuncSetAttribute(k_u3_probe, cudaFuncAttributePreferredSharedMemoryCarveout, uc.carveout));
        k_u3_probe<<<num_sms, 128, uc.s_pad>>>(d_rec, 2'000ull);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaFree(d_rec));
}

static void run_u3_impl() {
    int num_sms = 0, smem_sm = 0, smem_blk = 0, smem_optin = 0, smem_rsv = 0, max_thr = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms,    cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&smem_sm,    cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&smem_blk,   cudaDevAttrMaxSharedMemoryPerBlock, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&smem_rsv,   cudaDevAttrReservedSharedMemoryPerBlock, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_thr,    cudaDevAttrMaxThreadsPerMultiProcessor, 0));
    printf("[U3] Device SMEM props: perSM=%d B (%d KiB), perBlk=%d B, optin=%d B (%d KiB), reserved=%d B, maxThr/SM=%d\n",
           smem_sm, smem_sm / 1024, smem_blk, smem_optin, smem_optin / 1024, smem_rsv, max_thr);

    const int grid = 16 * num_sms;
    PdlRec* d_rec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rec, grid * sizeof(PdlRec)));
    std::vector<PdlRec> h_rec(grid);

    FILE* f = open_file(out_path("u3_carveout.csv").c_str(), "w");
    fprintf(f, "tag,carveout_req,s_pad_bytes,attr_carveout,attr_max_dyn,occ_api,max_live_per_sm,mid_min,mid_max,span_us\n");

    for (const auto& uc : kU3Cases) {
        CUDA_CHECK(cudaFuncSetAttribute(k_u3_probe, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        uc.s_pad > 48 * 1024 ? smem_optin : 48 * 1024));
        CUDA_CHECK(cudaFuncSetAttribute(k_u3_probe, cudaFuncAttributePreferredSharedMemoryCarveout, uc.carveout));
        cudaFuncAttributes fa{};
        CUDA_CHECK(cudaFuncGetAttributes(&fa, k_u3_probe));
        int occ_api = -1;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_api, k_u3_probe, 128, uc.s_pad));

        // Warmup + live residency check
        k_u3_probe<<<num_sms, 128, uc.s_pad>>>(d_rec, 5'000ull);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemset(d_rec, 0, grid * sizeof(PdlRec)));
        k_u3_probe<<<grid, 128, uc.s_pad>>>(d_rec, 200'000ull);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, grid * sizeof(PdlRec), cudaMemcpyDeviceToHost));

        unsigned long long t0 = ~0ull, t1 = 0;
        for (const auto& r : h_rec) { t0 = std::min(t0, r.t_pre); t1 = std::max(t1, r.t_exit); }
        long long pairs = 0; int max_live = 0;
        overlap_stats_generic(h_rec, pdl_start, pdl_end, pairs, max_live);
        // Also compute live CTAs/SM at t = t0 + 100 us (strict mid-wave snapshot, immune to wave-boundary tick overlap)
        std::map<uint32_t, int> mid_cnt;
        unsigned long long t_mid = t0 + 100'000ull;
        for (const auto& r : h_rec) if (r.t_pre < t_mid && t_mid < r.t_exit) mid_cnt[r.smid]++;
        int mid_max = 0, mid_min = INT_MAX;
        for (auto& [sm, c] : mid_cnt) { mid_max = std::max(mid_max, c); mid_min = std::min(mid_min, c); }
        if (mid_min == INT_MAX) mid_min = 0;

        printf("[U3] %-10s req_carv=%3d S_pad=%6d B (%3dK) | occ_api=%2d max_live=%2d mid_wave=[%2d..%2d] span=%6.1f us\n",
               uc.tag, uc.carveout, uc.s_pad, uc.s_pad / 1024, occ_api, max_live, mid_min, mid_max, (t1 - t0) / 1e3);
        fprintf(f, "%s,%d,%d,%d,%zu,%d,%d,%d,%d,%.3f\n",
                uc.tag, uc.carveout, uc.s_pad, fa.preferredShmemCarveout, fa.maxDynamicSharedSizeBytes,
                occ_api, max_live, mid_min, mid_max, (t1 - t0) / 1e3);
    }
    fclose(f);
    CUDA_CHECK(cudaFree(d_rec));

    // L1 physical capacity pointer-chase knee across 5 carveout/S_pad configs
    printf("\n--- [U3-L1] Physical L1 Pointer-Chase Latency Knee (cycles/load, 128B stride) ---\n");
    struct L1Cfg { const char* name; int carveout; int s_pad; };
    const L1Cfg l1cfgs[] = {
        {"c0_pad0K",     0,      0},
        {"c0_pad3K",     0,   3072},
        {"c0_pad31K",    0,  31744},
        {"c0_pad63K",    0,  64512},
        {"c100_pad0K", 100,      0},
    };
    const int ws_kib[] = {32, 64, 96, 128, 160, 192, 224, 240, 256, 320, 512};
    const int max_elems = (512 * 1024) / 4;
    uint32_t* d_arr = nullptr;
    unsigned long long* d_clk = nullptr;
    uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_arr, max_elems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_clk, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));

    FILE* fl = open_file(out_path("u3_l1_chase.csv").c_str(), "w");
    fprintf(fl, "cfg,carveout,s_pad,ws_kib,cycles_per_load\n");

    for (const auto& lc : l1cfgs) {
        CUDA_CHECK(cudaFuncSetAttribute(k_u3_l1_chase, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        lc.s_pad > 48 * 1024 ? smem_optin : 48 * 1024));
        CUDA_CHECK(cudaFuncSetAttribute(k_u3_l1_chase, cudaFuncAttributePreferredSharedMemoryCarveout, lc.carveout));
        printf("[U3-L1] %-11s:", lc.name);
        for (int kb : ws_kib) {
            const int n_lines = (kb * 1024) / 128; // 128B cache-line stride = 32 uint32s
            std::vector<uint32_t> h_arr(n_lines * 32, 0);
            // Sattolo's algorithm: guaranteed single-cycle random permutation of all n_lines cache lines
            std::vector<int> perm(n_lines);
            std::iota(perm.begin(), perm.end(), 0);
            uint32_t rng = 0x9e3779b9u ^ uint32_t(kb);
            for (int i = n_lines - 1; i > 0; --i) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                int j = int(rng % uint32_t(i));
                std::swap(perm[i], perm[j]);
            }
            for (int i = 0; i < n_lines; ++i) {
                h_arr[i * 32] = uint32_t(perm[i]) * 32u;
            }
            CUDA_CHECK(cudaMemcpy(d_arr, h_arr.data(), h_arr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            const int steps = 8192;
            const int warm = std::max(n_lines * 2, 2048);
            k_u3_l1_chase<<<1, 128, lc.s_pad>>>(d_arr, steps, warm, d_clk, d_sink);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            unsigned long long cyc = 0;
            CUDA_CHECK(cudaMemcpy(&cyc, d_clk, sizeof(cyc), cudaMemcpyDeviceToHost));
            double cpl = double(cyc) / steps;
            printf(" %dK=%.1f", kb, cpl);
            fprintf(fl, "%s,%d,%d,%d,%.2f\n", lc.name, lc.carveout, lc.s_pad, kb, cpl);
        }
        printf("\n");
    }
    fclose(fl);
    CUDA_CHECK(cudaFree(d_arr));
    CUDA_CHECK(cudaFree(d_clk));
    CUDA_CHECK(cudaFree(d_sink));
}

static void stage_u3() {
    printf("\n==================== STAGE 4: U3 CARVEOUT CHECK (+ ncu + L1 KNEE) ====================\n");
    int rc = run_isolated("u3_main", 45, [] { run_u3_impl(); });
    if (rc != 0) printf("[U3] main failed rc=%d\n", rc);

    // Run ncu on u3_ncu_child to read exact hardware launch__shared_mem_config_size!
    const std::string ncu_csv = out_path("u3_ncu.csv");
    std::string cmd =
        "NCU=$(which ncu 2>/dev/null || find /usr/local/cuda /opt/nvidia/nsight-compute -name ncu -type f 2>/dev/null | head -n1); "
        "if [ -n \"$NCU\" ]; then "
        "  echo \"[U3-NCU] using $NCU\"; "
        "  \"$NCU\" --clock-control none --csv --kernel-name k_u3_probe "
        "    --metrics launch__shared_mem_config_size,launch__shared_mem_per_block,launch__shared_mem_per_block_driver,launch__shared_mem_per_block_allocated,launch__occupancy_limit_shared_mem,launch__occupancy_limit_blocks,launch__occupancy_limit_registers,launch__occupancy_limit_warps "
        "    /proc/self/exe u3_ncu_child > \"" + ncu_csv + "\" 2>&1; "
        "  echo \"[U3-NCU] exit=$? lines=$(wc -l < '" + ncu_csv + "')\"; "
        "  head -n 40 \"" + ncu_csv + "\"; "
        "else echo '[U3-NCU] ncu not found'; fi";
    // Note: /proc/self/exe inside sh -c would be /bin/sh! Resolve exe path first via readlink!
    char exe_buf[4096];
    ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        exe_buf[n] = '\0';
        std::string exe_path(exe_buf);
        size_t pos = cmd.find("/proc/self/exe");
        if (pos != std::string::npos) cmd.replace(pos, 14, "\"" + exe_path + "\"");
        std::fflush(stdout);
        int nrc = system(cmd.c_str());
        printf("[U3-NCU] shell rc=%d\n", nrc);
    }
}

// ============================================================================
// STAGE 5: SURGICAL FOLLOW-UP (Symmetric 2x2 Die Ping + B1+B2 vs VRC PDL + c0_0K trace)
// ============================================================================
static void run_followup_impl() {
    CUDA_CHECK(cudaFree(0));
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));

    // --- 5a. Symmetric 2x2 Die Ping-Pong (find L2 flag on Fast Die AND on Slow Die) ---
    printf("\n--- [5a] Symmetric 2x2 Die Ping-Pong (Fast-Die L2 Flag vs Slow-Die L2 Flag) ---\n");
    {
        const int grid = 10 * num_sms;
        ClkRec* d_rec = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rec, grid * sizeof(ClkRec)));
        std::vector<ClkRec> h_rec(grid);
        k_cad_dormant_rel_clk<<<grid, 32>>>(d_rec, 10'000ull, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        k_cad_dormant_rel_clk<<<grid, 32>>>(d_rec, 200'000ull, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, grid * sizeof(ClkRec), cudaMemcpyDeviceToHost));
        CadSummary cs = analyze_cadence(h_rec, num_sms, true);
        CUDA_CHECK(cudaFree(d_rec));

        std::vector<int> fast_sms, slow_sms;
        for (int s = 0; s < num_sms; ++s) {
            if (cs.fast_map[s] == 1) fast_sms.push_back(s);
            else if (cs.fast_map[s] == 0) slow_sms.push_back(s);
        }
        printf("[5a] GPU split: %zu fast / %zu slow\n", fast_sms.size(), slow_sms.size());

        // Allocate 128 flags at 4 KiB stride (512 KiB) to hit L2 slices on both dies
        const int n_slots = 128;
        const size_t stride_u32 = 1024; // 4 KiB
        uint32_t* d_pool = nullptr;
        unsigned long long* d_clk = nullptr;
        int* d_ok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_pool, n_slots * stride_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_clk, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_ok, sizeof(int)));

        auto ping_slot = [&](int slot, int a, int b) -> double {
            const int rounds = 64;
            uint32_t* flg = d_pool + slot * stride_u32;
            CUDA_CHECK(cudaMemset(flg, 0, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_clk, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_ok, 0, sizeof(int)));
            k_die_ping<<<num_sms, 32>>>(flg, uint32_t(a), uint32_t(b), rounds, d_clk, d_ok);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            unsigned long long clk = 0; int ok = 0;
            CUDA_CHECK(cudaMemcpy(&clk, d_clk, sizeof(clk), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&ok, d_ok, sizeof(ok), cudaMemcpyDeviceToHost));
            return ok ? double(clk) / rounds : -1.0;
        };

        int slot_fast_die = -1, slot_slow_die = -1;
        for (int sl = 0; sl < n_slots && (slot_fast_die < 0 || slot_slow_die < 0); ++sl) {
            double r_ff = ping_slot(sl, fast_sms[0], fast_sms[1]);
            double r_ss = ping_slot(sl, slow_sms[0], slow_sms[1]);
            if (slot_fast_die < 0 && r_ff > 0 && r_ff < 2400.0 && r_ss > 2600.0) slot_fast_die = sl;
            if (slot_slow_die < 0 && r_ss > 0 && r_ss < 2400.0 && r_ff > 2600.0) slot_slow_die = sl;
        }
        printf("[5a] Found L2 slots: fast_die_slot=%d, slow_die_slot=%d\n", slot_fast_die, slot_slow_die);

        FILE* f = open_file(out_path("die_ping_sym.csv").c_str(), "w");
        fprintf(f, "flag_die,slot,smid,fast,rtt_to_fast_anchor_clk,rtt_to_slow_anchor_clk\n");
        for (auto [lbl, sl] : std::vector<std::pair<const char*, int>>{{"fast_die_L2", slot_fast_die}, {"slow_die_L2", slot_slow_die}}) {
            if (sl < 0) continue;
            std::vector<double> ff, fs_v, sf, ss;
            for (int s = 0; s < num_sms; ++s) {
                double rf = (s == fast_sms[0]) ? 0.0 : ping_slot(sl, fast_sms[0], s);
                double rs = (s == slow_sms[0]) ? 0.0 : ping_slot(sl, slow_sms[0], s);
                fprintf(f, "%s,%d,%d,%d,%.1f,%.1f\n", lbl, sl, s, cs.fast_map[s], rf, rs);
                if (cs.fast_map[s] == 1) {
                    if (rf > 0) ff.push_back(rf);
                    if (rs > 0) fs_v.push_back(rs);
                } else {
                    if (rf > 0) sf.push_back(rf);
                    if (rs > 0) ss.push_back(rs);
                }
            }
            printf("[5a] %-12s (slot=%3d): fast<->fast=%.1f | slow<->slow=%.1f | fast<->slow=%.1f | slow<->fast=%.1f\n",
                   lbl, sl, median(ff), median(ss), median(fs_v), median(sf));
        }
        fclose(f);
        CUDA_CHECK(cudaFree(d_pool));
        CUDA_CHECK(cudaFree(d_clk));
        CUDA_CHECK(cudaFree(d_ok));
    }

    // --- 5b. Head-to-Head: B1+B2 (carveout + dummy SMEM) vs VRC under PDL Co-Residency ---
    printf("\n--- [5b] Head-to-Head: B1+B2 Dummy-SMEM Cap vs VRC Cap under PDL Co-Residency ---\n");
    {
        cudaStream_t s_main;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s_main, cudaStreamNonBlocking));
        CUstream cu_s = reinterpret_cast<CUstream>(s_main);
        PdlRec *d_a = nullptr, *d_b = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, 16 * num_sms * sizeof(PdlRec)));
        CUDA_CHECK(cudaMalloc(&d_b,  8 * num_sms * sizeof(PdlRec)));

        CUmodule m_a20 = nullptr, m_a40 = nullptr, m_b00 = nullptr;
        CUfunction f_a20 = nullptr, f_a40 = nullptr, f_b00 = nullptr;
        // Wait: reuse PDL_PRIM_0x10 (cap 8), PDL_PRIM_0x15 (cap 6), PDL_PRIM_0x30 (cap 2), PDL_DEP_0x00 (uncharged)
        CU_CHECK(cuModuleLoadData(&m_a20, find_p2_cubin("PDL_PRIM_0x15")->data));
        CU_CHECK(cuModuleGetFunction(&f_a20, m_a20, "k_pdl_prim_128"));
        CU_CHECK(cuModuleLoadData(&m_a40, find_p2_cubin("PDL_PRIM_0x30")->data));
        CU_CHECK(cuModuleGetFunction(&f_a40, m_a40, "k_pdl_prim_128"));
        CU_CHECK(cuModuleLoadData(&m_b00, find_p2_cubin("PDL_DEP_0x00")->data));
        CU_CHECK(cuModuleGetFunction(&f_b00, m_b00, "k_pdl_dep_128"));

        FILE* f = open_file(out_path("pdl_b1b2_vs_vrc.csv").c_str(), "w");
        fprintf(f, "arm,carveout_A,s_pad_A,carveout_B,ga,gb,a_max_live,b_coresident,b_total,b_max_live_during_A,med_Bpre_minus_Aend_us\n");

        const unsigned long long hold_a = 200'000ull, hold_b = 20'000ull;

        struct B1B2Arm { const char* name; int carv_a; int spad_a; int carv_b; int bps_a; int bps_b; };
        const B1B2Arm arms[] = {
            {"B1B2_c0_pad1K_cap4_Bdef",   0, 1024, -1, 4, 4},
            {"B1B2_c0_pad1K_cap4_Bc0",    0, 1024,  0, 4, 4},
            {"B1B2_c0_pad3K_cap2_Bdef",   0, 3072, -1, 2, 4},
            {"B1B2_c0_pad3K_cap2_Bc0",    0, 3072,  0, 2, 4},
            {"B1B2_c4_pad3K_cap4_Bdef",   4, 3072, -1, 4, 4},
            {"B1B2_c4_pad3K_cap4_Bc4",    4, 3072,  4, 4, 4},
            {"B1B2_c8_pad3K_cap8_Bc8",    8, 3072,  8, 8, 4},
            {"B1B2_c29_pad15K_cap6_Bc29",29,15360, 29, 6, 4},
            {"B1B2_c29_pad15K_cap6_Bdef",29,15360, -1, 6, 4},
        };
        for (const auto& a : arms) {
            int ga = a.bps_a * num_sms, gb = a.bps_b * num_sms;
            CUDA_CHECK(cudaFuncSetAttribute(k_pdl_prim_smem_pad, cudaFuncAttributePreferredSharedMemoryCarveout, a.carv_a));
            CUDA_CHECK(cudaFuncSetAttribute(k_pdl_dep_u3_128,    cudaFuncAttributePreferredSharedMemoryCarveout, a.carv_b));

            // Warmup + run
            for (int rep = -1; rep < 2; ++rep) {
                unsigned long long ha_ns = (rep < 0) ? 5'000ull : hold_a;
                unsigned long long hb_ns = (rep < 0) ? 5'000ull : hold_b;
                CUDA_CHECK(cudaMemsetAsync(d_a, 0, ga * sizeof(PdlRec), s_main));
                CUDA_CHECK(cudaMemsetAsync(d_b, 0, gb * sizeof(PdlRec), s_main));
                CUDA_CHECK(cudaStreamSynchronize(s_main));

                k_pdl_prim_smem_pad<<<ga, 128, a.spad_a, s_main>>>(d_a, ha_ns);
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(gb, 1, 1); cfg.blockDim = dim3(128, 1, 1); cfg.stream = s_main;
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cfg.attrs = &attr; cfg.numAttrs = 1;
                CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_pdl_dep_u3_128, d_b, hb_ns));
                CUDA_CHECK(cudaStreamSynchronize(s_main));
                if (rep != 0) continue;

                std::vector<PdlRec> ha(ga), hb(gb);
                CUDA_CHECK(cudaMemcpy(ha.data(), d_a, ga * sizeof(PdlRec), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hb.data(), d_b, gb * sizeof(PdlRec), cudaMemcpyDeviceToHost));
                PdlMetrics m = compute_pdl_metrics(ha, hb);
                printf("[5b] %-28s A_live=%2d B_cores=%4d/%-4d (max/SM=%2d) med(Bpre-Aend)=%+7.1f us\n",
                       a.name, m.a_max_live, m.b_coresident_ctas, m.b_total_ctas,
                       m.b_max_live_during_A, m.b_med_start_minus_Aend_us);
                fprintf(f, "%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f\n",
                        a.name, a.carv_a, a.spad_a, a.carv_b, ga, gb, m.a_max_live,
                        m.b_coresident_ctas, m.b_total_ctas, m.b_max_live_during_A,
                        m.b_med_start_minus_Aend_us);
            }
        }

        // Now VRC cap=6 and VRC cap=2 controls (zero dummy SMEM!)
        for (auto [lbl, fnA, bpsA] : std::vector<std::tuple<const char*, CUfunction, int>>{
                {"VRC_v21_cap6_pad0_B00", f_a20, 6}, {"VRC_v48_cap2_pad0_B00", f_a40, 2}}) {
            int ga = bpsA * num_sms, gb = 4 * num_sms;
            unsigned long long pre0 = 0, pa = hold_a, pb = hold_b; int trig = 1, w1 = 1;
            void *dpa = d_a, *dpb = d_b;
            void *aa[] = { &dpa, &pre0, &pa, &trig };
            void *ab[] = { &dpb, &pb, &w1 };
            CUDA_CHECK(cudaMemsetAsync(d_a, 0, ga * sizeof(PdlRec), s_main));
            CUDA_CHECK(cudaMemsetAsync(d_b, 0, gb * sizeof(PdlRec), s_main));
            CUDA_CHECK(cudaStreamSynchronize(s_main));
            launch_cu_pdl(fnA, ga, 128, cu_s, false, aa);
            launch_cu_pdl(f_b00, gb, 128, cu_s, true, ab);
            CUDA_CHECK(cudaStreamSynchronize(s_main));
            std::vector<PdlRec> ha(ga), hb(gb);
            CUDA_CHECK(cudaMemcpy(ha.data(), d_a, ga * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb.data(), d_b, gb * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            PdlMetrics m = compute_pdl_metrics(ha, hb);
            printf("[5b] %-28s A_live=%2d B_cores=%4d/%-4d (max/SM=%2d) med(Bpre-Aend)=%+7.1f us\n",
                   lbl, m.a_max_live, m.b_coresident_ctas, m.b_total_ctas,
                   m.b_max_live_during_A, m.b_med_start_minus_Aend_us);
            fprintf(f, "%s,-1,0,-1,%d,%d,%d,%d,%d,%d,%.3f\n",
                    lbl, ga, gb, m.a_max_live, m.b_coresident_ctas, m.b_total_ctas,
                    m.b_max_live_during_A, m.b_med_start_minus_Aend_us);
        }
        fclose(f);
        CU_CHECK(cuModuleUnload(m_a20));
        CU_CHECK(cuModuleUnload(m_a40));
        CU_CHECK(cuModuleUnload(m_b00));
        CUDA_CHECK(cudaStreamDestroy(s_main));
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
    }

    // --- 5c. Exact per-CTA trace on SM 0 for c0_0K vs c4_1K vs c8_3K ---
    printf("\n--- [5c] Per-CTA trace on SM 0 for c0_0K vs c4_1K vs c8_3K ---\n");
    {
        const int grid = 16 * num_sms;
        PdlRec* d_rec = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rec, grid * sizeof(PdlRec)));
        std::vector<PdlRec> h_rec(grid);
        FILE* f = open_file(out_path("u3_quirk_trace.csv").c_str(), "w");
        fprintf(f, "tag,block,smid,t_pre_ns,t_exit_ns\n");
        for (auto [tag, carv, spad] : std::vector<std::tuple<const char*, int, int>>{
                {"c0_0K", 0, 0}, {"c4_1K", 4, 1024}, {"c8_3K", 8, 3072}}) {
            CUDA_CHECK(cudaFuncSetAttribute(k_u3_probe, cudaFuncAttributePreferredSharedMemoryCarveout, carv));
            k_u3_probe<<<num_sms, 128, spad>>>(d_rec, 5'000ull);
            CUDA_CHECK(cudaDeviceSynchronize());
            k_u3_probe<<<grid, 128, spad>>>(d_rec, 200'000ull);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, grid * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            unsigned long long t0 = ~0ull;
            for (const auto& r : h_rec) t0 = std::min(t0, r.t_pre);
            std::vector<std::pair<int, PdlRec>> sm0;
            for (int b = 0; b < grid; ++b) if (h_rec[b].smid == 0) sm0.push_back({b, h_rec[b]});
            std::sort(sm0.begin(), sm0.end(), [](auto& a, auto& b) { return a.second.t_pre < b.second.t_pre; });
            printf("[5c] %s SM 0 (%zu CTAs):\n", tag, sm0.size());
            for (auto& [b, r] : sm0) {
                printf("  blk=%4d  t_pre=%7.2f us  t_exit=%7.2f us\n",
                       b, (r.t_pre - t0) / 1e3, (r.t_exit - t0) / 1e3);
                fprintf(f, "%s,%d,%u,%llu,%llu\n", tag, b, r.smid, r.t_pre - t0, r.t_exit - t0);
            }
        }
        fclose(f);
        CUDA_CHECK(cudaFree(d_rec));
    }
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "u3_ncu_child") {
        run_u3_ncu_child();
        return 0;
    }

    printf("# part2_lab run dir: %s | mode: %s\n", run_dir().c_str(), mode.c_str());

    if (mode == "all" || mode == "pool") {
        printf("\n==================== STAGE 1: EXACT P=128 POOL LOCK & KNIFE-EDGE ====================\n");
        int rc = run_isolated("pool", 40, [] { run_pool_impl(); });
        if (rc != 0) printf("[POOL] FAILED rc=%d\n", rc);
    }
    if (mode == "all" || mode == "cadence" || mode == "cad_u3") {
        stage_cadence();
    }
    if (mode == "all" || mode == "pdl") {
        printf("\n==================== STAGE 3: PDL x VRC COMPLETE MATRIX ====================\n");
        int rc = run_isolated("pdl", 60, [] { run_pdl_impl(); });
        if (rc != 0) printf("[PDL] FAILED rc=%d\n", rc);
    }
    if (mode == "all" || mode == "u3" || mode == "cad_u3") {
        stage_u3();
    }
    if (mode == "followup") {
        printf("\n==================== STAGE 5: SURGICAL FOLLOW-UP ====================\n");
        int rc = run_isolated("followup", 45, [] { run_followup_impl(); });
        if (rc != 0) printf("[FOLLOWUP] FAILED rc=%d\n", rc);
    }
    printf("\n# PART 2 LAB COMPLETE\n");
    return 0;
}
