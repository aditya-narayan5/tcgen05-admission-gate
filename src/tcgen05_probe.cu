// tcgen05_probe.cu: the first experiments of the post (§1, §2): where tcgen05.alloc puts each CTA, when the next
// CTA is admitted, and which instruction is responsible.
//
//   tcgen05_probe probe GRID HOLD_US REPS   probes A-F: early / late / split relinquish, permit only,
//                                           relinquish only, the dormant kernel (per-CTA trace -> probe_grid*.csv)
//   tcgen05_probe isolate GRID HOLD_US REPS the dead-code isolation matrix (§2, sidenote [3])
//   tcgen05_probe xf                        two kernels on two streams: does one CTA's permit block the other's?
//
// Build: nvcc -std=c++17 -O3 -gencode arch=compute_100a,code=sm_100a src/tcgen05_probe.cu -o build/tcgen05_probe
// Output goes to $OUT_DIR (default: the current directory). src/hero_toggles.cu includes this file.

#include <vector>
#include <algorithm>
#include <map>
#include <string>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <chrono>
#include <array>


#include <climits>
#include <cstdarg>
#include <cstring>


#define CUDA_CHECK(call)                                                \
do {                                                                    \
    cudaError_t err_ = (call);                                          \
    if (err_ != cudaSuccess) {                                          \
        fprintf(stderr, "CUDA Error at %s:%d: %s -> %s\n",              \
                __FILE__, __LINE__, #call, cudaGetErrorString(err_));   \
        std::abort();                                                   \
    }                                                                   \
} while (0)


enum Mode : int {
    EARLY_RELINQUISH = 0, // alloc -> relinquish -> sleep -> dealloc
    LATE_RELINQUISH  = 1, // alloc -> sleep -> relinquish -> dealloc
    NO_TCGEN05       = 2, // no tcgen05 instructions in this instantiation at all
    PERMIT_ONLY      = 3, // alloc -> dealloc -> sleep -> relinquish (holds permit, 0 columns)
    RELINQUISH_ONLY  = 4, // relinquish -> sleep (no alloc)
    SPLIT_SLEEP      = 5, // alloc -> sleep -> relinquish -> sleep -> dealloc
};

__host__ __device__ constexpr bool uses_alloc(Mode m) {
    return m == EARLY_RELINQUISH || m == LATE_RELINQUISH ||
           m == PERMIT_ONLY      || m == SPLIT_SLEEP;
}


constexpr uint32_t kNoAddr = 0xFFFFFFFFu;

// Raw globaltimer values; 0 == "event did not happen in this mode".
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

__device__ __forceinline__ void spin_ns(unsigned long long ns) {
    const unsigned long long t0 = now();
    while (now() - t0 < ns) { }
    __syncwarp();
}

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

// Deadline-based hold; reconverge before any .sync.aligned instruction.
__device__ __forceinline__ void hold_ns(unsigned long long ns) {
    const unsigned long long t0 = now();
    while (now() - t0 < ns) __nanosleep(256);
    __syncwarp();
}

template <int NCOLS>
__device__ __forceinline__ void tmem_alloc(uint32_t smem_slot) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_slot), "r"(NCOLS) : "memory");
}

template <int NCOLS>
__device__ __forceinline__ void tmem_dealloc(uint32_t taddr) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(taddr), "r"(NCOLS) : "memory");
}

__device__ __forceinline__ void tmem_relinquish() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

// Make the address written by tcgen05.alloc visible to all threads.
__device__ __forceinline__ uint32_t read_tmem_base(const uint32_t* slot) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    return *slot;
}

// ---------------------------------------------------------------- kernels
// Launch with exactly one warp (blockDim = 32): alloc/dealloc/relinquish are
// warp-collective, so more warps would mean more allocations per CTA.

template <Mode M, int NCOLS>
__global__ void __launch_bounds__(32)
tmem_probe(Rec* out, unsigned long long hold, int /*unused*/) {
    static_assert(!uses_alloc(M) ||
                  (NCOLS >= 32 && NCOLS <= 512 && (NCOLS & (NCOLS - 1)) == 0),
                  "nCols must be a power of two in [32, 512]");

    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));

    Rec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.t_pre = now();

    if constexpr (M == EARLY_RELINQUISH) {
        tmem_alloc<NCOLS>(slot);
        r.addr = read_tmem_base(&tmem_base);   r.t_alloc = now();
        tmem_relinquish();                     r.t_rel   = now();
        hold_ns(hold);
        tmem_dealloc<NCOLS>(r.addr);           r.t_del   = now();
    } else if constexpr (M == LATE_RELINQUISH) {
        tmem_alloc<NCOLS>(slot);
        r.addr = read_tmem_base(&tmem_base);   r.t_alloc = now();
        hold_ns(hold);
        tmem_relinquish();                     r.t_rel   = now();
        tmem_dealloc<NCOLS>(r.addr);           r.t_del   = now();
    } else if constexpr (M == NO_TCGEN05) {
        hold_ns(hold);
    } else if constexpr (M == PERMIT_ONLY) {
        tmem_alloc<NCOLS>(slot);
        r.addr = read_tmem_base(&tmem_base);   r.t_alloc = now();
        tmem_dealloc<NCOLS>(r.addr);           r.t_del   = now();
        hold_ns(hold);
        tmem_relinquish();                     r.t_rel   = now();
    } else if constexpr (M == RELINQUISH_ONLY) {
        tmem_relinquish();                     r.t_rel   = now();
        hold_ns(hold);
    } else if constexpr (M == SPLIT_SLEEP) {
        tmem_alloc<NCOLS>(slot);
        r.addr = read_tmem_base(&tmem_base);   r.t_alloc = now();
        hold_ns(hold);
        tmem_relinquish();                     r.t_rel   = now();
        hold_ns(hold);
        tmem_dealloc<NCOLS>(r.addr);           r.t_del   = now();
    }

    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// Control variant: tcgen05 instructions ARE in the binary, but never executed.
// Host always passes arm = 0; the compiler cannot prove that, so the code stays.
__global__ void __launch_bounds__(32)
tmem_probe_dormant(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));

    Rec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.t_pre = now();

    if (arm) {
        tmem_alloc<32>(slot);
        r.addr = read_tmem_base(&tmem_base);   r.t_alloc = now();
        tmem_relinquish();                     r.t_rel   = now();
        tmem_dealloc<32>(r.addr);              r.t_del   = now();
    }
    hold_ns(hold);

    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// alloc is in the binary (arm=0 at runtime, so it never runs); relinquish always runs
__global__ void __launch_bounds__(32)
tmem_probe_dormant_rel(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (arm) { tmem_alloc<32>(slot); r.addr = read_tmem_base(&tmem_base); r.t_alloc = now(); }
    tmem_relinquish();                         r.t_rel = now();
    hold_ns(hold);
    if (arm) { tmem_dealloc<32>(r.addr);       r.t_del = now(); }
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// ============================================================ Experiment F
// H1: VRC_CTA_INIT_COUNT (0x80) does not depend on NCOLS or shared-memory size.

// DORMANT with a column-count parameter: alloc/dealloc in binary, never executed.
template <int NCOLS>
__global__ void __launch_bounds__(32)
tmem_probe_dormant_n(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (arm) {
        tmem_alloc<NCOLS>(slot);
        r.addr = read_tmem_base(&tmem_base);   r.t_alloc = now();
        tmem_relinquish();                     r.t_rel   = now();
        tmem_dealloc<NCOLS>(r.addr);           r.t_del   = now();
    }
    hold_ns(hold);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// DORMANT_RELINQUISH with a column-count parameter: relinquish always executes.
template <int NCOLS>
__global__ void __launch_bounds__(32)
tmem_probe_dormant_rel_n(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (arm) { tmem_alloc<NCOLS>(slot); r.addr = read_tmem_base(&tmem_base); r.t_alloc = now(); }
    tmem_relinquish();                         r.t_rel = now();
    hold_ns(hold);
    if (arm) { tmem_dealloc<NCOLS>(r.addr);    r.t_del = now(); }
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// Large static shared memory. Static (not dynamic) so the size is in the ELF
// (sharedSizeBytes) and the existing <<<grid, 32>>> launch path works unchanged.
// ~40 KB + 1 KB reserved per CTA -> smem-limited occupancy of ~5 CTAs/SM.
enum SmemMode : int { SMEM_PLAIN = 0, SMEM_DORMANT = 1, SMEM_DORMANT_REL = 2 };
constexpr int kBigSmemWords = 40 * 1024 / 4;

template <SmemMode S>
__global__ void __launch_bounds__(32)
smem_probe(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t big[kBigSmemWords];
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();

    // Volatile store keeps the array (and its ELF size) alive.
    volatile uint32_t* vb = big;
    vb[threadIdx.x * (kBigSmemWords / 32)] = threadIdx.x;

    if constexpr (S == SMEM_DORMANT || S == SMEM_DORMANT_REL) {
        if (arm) { tmem_alloc<32>(slot); r.addr = read_tmem_base(&tmem_base); r.t_alloc = now(); }
    }
    if constexpr (S == SMEM_DORMANT_REL) { tmem_relinquish(); r.t_rel = now(); }
    hold_ns(hold);
    if constexpr (S == SMEM_DORMANT || S == SMEM_DORMANT_REL) {
        if (arm) { tmem_dealloc<32>(r.addr); r.t_del = now(); }
    }
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// ---------------------------------------------------------------- host side

using ProbeKernel = void (*)(Rec*, unsigned long long, int);

struct Variant {
    const char* exp;      // A / B / C
    const char* name;     // label written to CSV
    ProbeKernel fn;
    int ncols;            // 0 = no allocation
};

static const Variant kProbeVariants[] = {
    // Experiment A: launched or stalled?
    {"A", "EARLY_RELINQUISH",   tmem_probe<EARLY_RELINQUISH, 32>,  32},
    {"A", "LATE_RELINQUISH",    tmem_probe<LATE_RELINQUISH, 32>,   32},
    {"A", "EARLY_RELINQUISH",   tmem_probe<EARLY_RELINQUISH, 128>, 128}, // reference
    {"A", "LATE_RELINQUISH",    tmem_probe<LATE_RELINQUISH, 128>,  128},
    // Experiment B: permit or columns?
    {"B", "NO_TCGEN05_PLAIN",   tmem_probe<NO_TCGEN05, 0>,         0},   // no tcgen05 in SASS
    {"B", "NO_TCGEN05_DORMANT", tmem_probe_dormant,                0},   // tcgen05 in SASS, not executed
    {"B", "PERMIT_ONLY",        tmem_probe<PERMIT_ONLY, 32>,       32},
    {"B", "RELINQUISH_ONLY",    tmem_probe<RELINQUISH_ONLY, 0>,    0},
    // Experiment C: what releases the gate?
    {"C", "SPLIT_SLEEP",        tmem_probe<SPLIT_SLEEP, 32>,       32},
    {"E", "DORMANT_RELINQUISH", tmem_probe_dormant_rel, 0},
    {"F", "DORMANT_N32",        tmem_probe_dormant_n<32>,        32},
    {"F", "DORMANT_N64",        tmem_probe_dormant_n<64>,        64},
    {"F", "DORMANT_N128",       tmem_probe_dormant_n<128>,      128},
    {"F", "DORMANT_N256",       tmem_probe_dormant_n<256>,      256},
    {"F", "DORMANT_N512",       tmem_probe_dormant_n<512>,      512},
    {"F", "DORMANT_REL_N32",    tmem_probe_dormant_rel_n<32>,    32},
    {"F", "DORMANT_REL_N512",   tmem_probe_dormant_rel_n<512>,  512},
    {"F", "EARLY_RELINQUISH",   tmem_probe<EARLY_RELINQUISH, 64>,   64},
    {"F", "EARLY_RELINQUISH",   tmem_probe<EARLY_RELINQUISH, 256>, 256},
    {"F", "EARLY_RELINQUISH",   tmem_probe<EARLY_RELINQUISH, 512>, 512},
    {"F", "LATE_RELINQUISH",    tmem_probe<LATE_RELINQUISH, 512>,  512},
    {"F", "SMEM_PLAIN",         smem_probe<SMEM_PLAIN>,          0},
    {"F", "SMEM_DORMANT",       smem_probe<SMEM_DORMANT>,       32},
    {"F", "SMEM_DORMANT_REL",   smem_probe<SMEM_DORMANT_REL>,   32},
};

// =============================================================================
// Isolation variants: exact copies of tmem_probe_dormant. The ONLY difference
// is the content of the never-taken `if (arm)` branch. Host always passes
// arm = 0; it is a runtime value, so the compiler must keep the branch.
// tmem_base / slot are kept in every variant even where unused, so the
// scaffolding is identical across kernels.
// =============================================================================

// Out-of-line trap target for D_CALL. __noinline__ forces a real CALL so the
// kernel needs a call stack (CRS_STACK_SIZE) instead of an inlined trap.
static __device__ __noinline__ void isolate_trap_callee() { __trap(); }

// D_BARRIER: tests NUM_BARRIERS.
__global__ void __launch_bounds__(32)
tmem_isolate_barrier(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    (void)slot;

    Rec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.t_pre = now();

    if (arm) {
        __syncthreads();
    }
    hold_ns(hold);

    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// D_CALL: tests CRS_STACK_SIZE.
__global__ void __launch_bounds__(32)
tmem_isolate_call(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    (void)slot;

    Rec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.t_pre = now();

    if (arm) {
        isolate_trap_callee();
    }
    hold_ns(hold);

    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// D_ALLOC_ONLY: tests the tcgen05.alloc instruction itself.
// NOTE: alloc without relinquish/dealloc is an INVALID program if executed.
// That is acceptable here only because arm = 0 guarantees it never runs.
__global__ void __launch_bounds__(32)
tmem_isolate_alloc_only(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    (void)slot;

    Rec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.t_pre = now();

    if (arm) {
        tmem_alloc<32>(slot);
    }
    hold_ns(hold);

    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// D_DEALLOC_ONLY: dealloc vs. alloc. Also invalid if executed; never runs.
__global__ void __launch_bounds__(32)
tmem_isolate_dealloc_only(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    (void)slot;

    Rec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.t_pre = now();

    if (arm) {
        tmem_dealloc<32>(0);
    }
    hold_ns(hold);

    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// Reference variant for all attribute diffs.
static constexpr const char* kIsoRefName = "RELINQUISH_ONLY";

// Variant layout assumed: {exp, name, ncols, fn}.
static const Variant kIsolateVariants[] = {
    {"isolate", kIsoRefName,      tmem_probe<RELINQUISH_ONLY, 0>, 0},  // baseline (rename if needed)
    {"isolate", "DORMANT",        tmem_probe_dormant, 32},          // positive control
    {"isolate", "D_BARRIER",      tmem_isolate_barrier, 32},
    {"isolate", "D_CALL",         tmem_isolate_call, 32},
    {"isolate", "D_ALLOC_ONLY",   tmem_isolate_alloc_only, 32},
    {"isolate", "D_DEALLOC_ONLY", tmem_isolate_dealloc_only, 32},
};

// Pairs of CTAs on the same SM whose [t_pre, t_exit] intervals intersect,
// plus the max number of simultaneously live CTAs on any SM.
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

        // Sweep line for concurrency (exit before start on ties).
        std::vector<std::pair<unsigned long long, int>> ev;
        for (const Rec* r : list) { ev.push_back({r->t_pre, +1}); ev.push_back({r->t_exit, -1}); }
        std::sort(ev.begin(), ev.end());
        int cur = 0;
        for (auto& e : ev) { cur += e.second; max_conc = std::max(max_conc, cur); }
    }
}


// add: {"E", "DORMANT_RELINQUISH", tmem_probe_dormant_rel, 0},

// Open a CSV file for writing in the current working directory, or abort.
static FILE* open_csv(const char* path) {
    FILE* f = fopen(path, "w");
    if (!f) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    return f;
}

namespace fs = std::filesystem;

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
    static bool announced = false;
    if (!announced) { fprintf(stderr, "# run dir: %s\n", run_dir().c_str()); announced = true; }
    return (run_dir() / name).string();
}

static void put_t(FILE* f, unsigned long long t, unsigned long long t0) {
    if (t) fprintf(f, ",%llu", t - t0);
    else   fprintf(f, ",");
}

static void run_probe(int grid, int hold_us, int reps) {
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));

    Rec* d_rec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rec, grid * sizeof(Rec)));
    std::vector<Rec> h_rec(grid);

    std::string csv_name = "probe_grid" + std::to_string(grid) + "W" + std::to_string(hold_us);
    const std::string csv_path = out_path(csv_name.c_str());
    FILE* csv = open_csv(csv_path.c_str());

    fprintf(stderr, "# probe: grid=%d (%.2f CTAs/SM over %d SMs), hold=%d us, reps=%d -> %s\n",
            grid, double(grid) / num_sms, num_sms, hold_us, reps, csv_path.c_str());

    // Times are ns, normalized per launch to min(t_pre). Empty = event not in this mode.
    fprintf(csv, "exp,variant,ncols,hold_us,grid,rep,block,smid,"
                 "t_pre,t_alloc,t_rel,t_del,t_exit,addr\n");

    for (const Variant& v : kProbeVariants) {
        int occ = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, v.fn, 32, 0));

        // Warm-up (clocks, lazy module loading).
        v.fn<<<grid, 32>>>(d_rec, 10'000ull, 0);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int rep = 0; rep < reps; ++rep) {
            CUDA_CHECK(cudaMemset(d_rec, 0, grid * sizeof(Rec)));
            v.fn<<<grid, 32>>>(d_rec, 1000ull * hold_us, 0);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, grid * sizeof(Rec),
                                  cudaMemcpyDeviceToHost));

            unsigned long long t0 = ~0ull, t1 = 0;
            for (const Rec& r : h_rec) { t0 = std::min(t0, r.t_pre); t1 = std::max(t1, r.t_exit); }

            for (int b = 0; b < grid; ++b) {
                const Rec& r = h_rec[b];
                fprintf(csv, "%s,%s,%d,%d,%d,%d,%d,%u", v.exp, v.name, v.ncols, hold_us,
                        grid, rep, b, r.smid);
                put_t(csv, r.t_pre, t0);  put_t(csv, r.t_alloc, t0); put_t(csv, r.t_rel, t0);
                put_t(csv, r.t_del, t0);  put_t(csv, r.t_exit, t0);
                if (r.addr != kNoAddr) fprintf(csv, ",0x%x\n", r.addr);
                else                   fprintf(csv, ",\n");
            }

            long long pairs; int max_conc;
            overlap_stats(h_rec, pairs, max_conc);
            fprintf(stderr, "[%s] %-20s ncols=%3d rep=%d  occ_limit=%2d  overlap_pairs=%7lld  "
                            "max_live_per_sm=%2d  span=%.1f us\n",
                    v.exp, v.name, v.ncols, rep, occ, pairs, max_conc, (t1 - t0) / 1e3);
        }
    }

    fclose(csv);
    fprintf(stderr, "# wrote %s\n", csv_path.c_str());
    CUDA_CHECK(cudaFree(d_rec));
}

static void run_perf(int blocks_per_sm, int reps) {
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    const int grid = blocks_per_sm * num_sms;
    std::vector<Rec> h_rec(grid);

    // (1) Device-side record buffer, one Rec per CTA
    Rec* d_rec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rec, grid * sizeof(Rec)));

    struct PV { const char* name; ProbeKernel fn; };
    const PV variants[] = {
        {"NO_TCGEN05",       tmem_probe<NO_TCGEN05, 0>},
        {"EARLY_RELINQUISH", tmem_probe<EARLY_RELINQUISH, 32>},
        {"EARLY_RELINQUISH_64Col", tmem_probe<EARLY_RELINQUISH, 64>},
        {"LATE_RELINQUISH",  tmem_probe<LATE_RELINQUISH, 32>},
        {"DORMANT_RELINQUISH", tmem_probe_dormant_rel},
    };
    const int work_us[] = {5, 10, 20, 50};

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    const std::string csv_path = out_path("perf.csv");
    FILE* csv = open_csv(csv_path.c_str());
    FILE* cta = open_csv(out_path("perf_ctas.csv").c_str());


    fprintf(stderr, "# perf: grid=%d (%d x %d SMs), reps=%d -> %s\n",
            grid, blocks_per_sm, num_sms, reps, csv_path.c_str());
    fprintf(csv, "variant,work_us,grid,blocks_per_sm,num_sms,rep,ms\n");
    fprintf(cta, "variant,work_us,blocks_per_sm,rep,block,smid,t_pre,t_alloc,t_rel,t_exit\n");

    for (int w : work_us) {
        std::map<std::string, float> med;
        for (const PV& v : variants) {
            // (2) pass d_rec instead of nullptr
            v.fn<<<grid, 32>>>(d_rec, 1000ull * w, 0);   // warm-up
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> times;
            for (int rep = 0; rep < reps; ++rep) {
                // Clear records so stale data from a previous variant can't leak in
                // (e.g. NO_TCGEN05 never writes t_alloc, so it must read as 0).
                // This is enqueued before e0, so it is not part of the timing.
                CUDA_CHECK(cudaMemset(d_rec, 0, grid * sizeof(Rec)));

                CUDA_CHECK(cudaEventRecord(e0));
                v.fn<<<grid, 32>>>(d_rec, 1000ull * w, 0);
                CUDA_CHECK(cudaEventRecord(e1));
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                times.push_back(ms);
                fprintf(csv, "%s,%d,%d,%d,%d,%d,%.6f\n",
                        v.name, w, grid, blocks_per_sm, num_sms, rep, ms);
                CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, grid * sizeof(Rec), cudaMemcpyDeviceToHost));
                unsigned long long t0 = ~0ull;
                for (auto& r : h_rec) t0 = std::min(t0, r.t_pre);
                for (int b = 0; b < grid; ++b) {
                    const Rec& r = h_rec[b];
                    fprintf(cta, "%s,%d,%d,%d,%d,%u,%llu,%lld,%lld,%llu\n", v.name, w, blocks_per_sm, rep, b,
                            r.smid, r.t_pre - t0,
                            r.t_alloc ? (long long)(r.t_alloc - t0) : -1LL,
                            r.t_rel   ? (long long)(r.t_rel   - t0) : -1LL,
                            r.t_exit - t0);
                }
            }
            std::sort(times.begin(), times.end());
            med[v.name] = times[times.size() / 2];

            // (3) Device-side records from the LAST rep of this (variant, W)
            CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, grid * sizeof(Rec),
                                  cudaMemcpyDeviceToHost));
            std::map<uint32_t, int> cnt;
            int blocked = 0;
            for (auto& r : h_rec) {
                cnt[r.smid]++;
                if (r.t_alloc && r.t_alloc - r.t_pre > 1000) blocked++;
            }
            int nmax = 0;
            for (auto& [s, c] : cnt) nmax = std::max(nmax, c);
            fprintf(stderr, "  %s W=%d: max_ctas_per_sm=%d  ctas_blocked_in_alloc(>1us)=%d\n",
                    v.name, w, nmax, blocked);
        }

        fprintf(stderr, "work=%3d us  plain=%.3f ms  dormant_relinquish=%.3f ms early=%.3f ms early_64=%.3f ms  late=%.3f ms  "
                        "late/early=%.2fx  (fully serialized bound ~ %.3f ms)\n",
                w, med["NO_TCGEN05"], med["DORMANT_RELINQUISH"], med["EARLY_RELINQUISH"],med["EARLY_RELINQUISH_64Col"], med["LATE_RELINQUISH"],
                med["LATE_RELINQUISH"] / med["EARLY_RELINQUISH"],
                blocks_per_sm * w / 1e3);
    }

    fclose(csv);
    fprintf(stderr, "# wrote %s\n", csv_path.c_str());
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaFree(d_rec));
}

// Busy-wait on the host. std::this_thread::sleep_for has ~50-100 us granularity
// on Linux, which is useless for a 20 us delay.
static void spin_host_us(double us) {
    using clk = std::chrono::steady_clock;
    const auto until = clk::now() + std::chrono::duration_cast<clk::duration>(
                                        std::chrono::duration<double, std::micro>(us));
    while (clk::now() < until) { /* spin */ }
}

static void dump_recs(FILE* f, const char* kernel, const std::vector<Rec>& h, int n,
                      int late_bps, int delay_us, int rep, unsigned long long t0) {
    for (int b = 0; b < n; ++b) {
        const Rec& r = h[b];
        fprintf(f, "%d,%d,%d,%s,%d,%u,%lld,%lld,%lld,%lld\n",
                late_bps, delay_us, rep, kernel, b, r.smid,
                r.t_pre   ? (long long)(r.t_pre   - t0) : -1LL,
                r.t_alloc ? (long long)(r.t_alloc - t0) : -1LL,
                r.t_rel   ? (long long)(r.t_rel   - t0) : -1LL,
                r.t_exit  ? (long long)(r.t_exit  - t0) : -1LL);
    }
}

static void run_cross_kernel(int reps) {
    int num_sms = 0, concurrent = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentKernels, 0));
    if (!concurrent) fprintf(stderr, "# WARNING: device reports no concurrent kernel support\n");

    ProbeKernel kLate  = tmem_probe<LATE_RELINQUISH, 32>;
    ProbeKernel kPlain = tmem_probe<NO_TCGEN05, 0>;

    // Residency sanity check: 24 LATE + 8 PLAIN = 32 CTAs/SM, which is right at the
    // hardware max-blocks-per-SM limit. If occupancy is lower (regs/smem), PLAIN may be
    // starved of *slots*, not by the TMEM gate. Keep this in mind when interpreting.
    int occ_late = 0, occ_plain = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_late,  kLate,  32, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_plain, kPlain, 32, 0));
    fprintf(stderr, "# cross: occupancy late=%d plain=%d blocks/SM\n", occ_late, occ_plain);

    const int  late_bps_list[] = {0, 1, 24};   // 0 = baseline: plain kernel alone
    const int  delay_list[]    = {0, 20};      // host-side delay before launching B
    const int  plain_bps       = 8;
    const unsigned long long late_hold_ns  = 200'000ull;  // 200 us
    const unsigned long long plain_hold_ns =  10'000ull;  //  10 us

    const int max_ga = 24 * num_sms;
    const int gb     = plain_bps * num_sms;

    Rec *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, max_ga * sizeof(Rec)));
    CUDA_CHECK(cudaMalloc(&d_b, gb     * sizeof(Rec)));
    std::vector<Rec> h_a(max_ga), h_b(gb);

    cudaStream_t s1, s2;
    int least, greatest;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s1, cudaStreamNonBlocking, least));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s2, cudaStreamNonBlocking, greatest)); // PLAIN


    cudaEvent_t a0, a1, b0, b1;
    CUDA_CHECK(cudaEventCreate(&a0)); CUDA_CHECK(cudaEventCreate(&a1));
    CUDA_CHECK(cudaEventCreate(&b0)); CUDA_CHECK(cudaEventCreate(&b1));

    FILE* trials = open_csv(out_path("cross_trials.csv").c_str());
    FILE* ctas   = open_csv(out_path("cross_ctas.csv").c_str());
    fprintf(trials, "late_bps,delay_us,rep,grid_late,grid_plain,num_sms,"
                    "ms_late,ms_plain,b_launch_offset_ms,plain_span_us,plain_first_start_us\n");
    fprintf(ctas,   "late_bps,delay_us,rep,kernel,block,smid,t_pre,t_alloc,t_rel,t_exit\n");

    // Warm-up both kernels (module load, TMEM alloc path, etc.)
    kLate <<<num_sms, 32, 0, s1>>>(d_a, 1000ull, 0);
    kPlain<<<num_sms, 32, 0, s2>>>(d_b, 1000ull, 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int late_bps : late_bps_list) {
        const int ga = late_bps * num_sms;
        for (int delay_us : delay_list) {
            if (late_bps == 0 && delay_us != 0) continue;  // delay is meaningless without A
            for (int rep = 0; rep < reps; ++rep) {
                // Clear on the *same* non-blocking streams, then fully sync so the
                // clears are not part of the trial and can't race the kernels.
                if (ga) CUDA_CHECK(cudaMemsetAsync(d_a, 0, ga * sizeof(Rec), s1));
                CUDA_CHECK(cudaMemsetAsync(d_b, 0, gb * sizeof(Rec), s2));
                CUDA_CHECK(cudaDeviceSynchronize());

                // --- Kernel A: gated LATE kernel on s1
                CUDA_CHECK(cudaEventRecord(a0, s1));
                if (ga) kLate<<<ga, 32, 0, s1>>>(d_a, late_hold_ns, 0);
                CUDA_CHECK(cudaEventRecord(a1, s1));

                if (delay_us) spin_host_us(delay_us);

                // --- Kernel B: plain kernel on s2
                CUDA_CHECK(cudaEventRecord(b0, s2));
                kPlain<<<gb, 32, 0, s2>>>(d_b, plain_hold_ns, 0);
                CUDA_CHECK(cudaEventRecord(b1, s2));

                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());

                float ms_a = 0.f, ms_b = 0.f, off = 0.f;
                CUDA_CHECK(cudaEventElapsedTime(&ms_a, a0, a1));
                CUDA_CHECK(cudaEventElapsedTime(&ms_b, b0, b1));
                CUDA_CHECK(cudaEventElapsedTime(&off,  a0, b0));  // GPU-side launch gap

                if (ga) CUDA_CHECK(cudaMemcpy(h_a.data(), d_a, ga * sizeof(Rec), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_b.data(), d_b, gb * sizeof(Rec), cudaMemcpyDeviceToHost));

                // Shared t0 across BOTH kernels (requires %globaltimer timestamps)
                unsigned long long t0 = ~0ull;
                for (int i = 0; i < ga; ++i) if (h_a[i].t_pre) t0 = std::min(t0, h_a[i].t_pre);
                for (int i = 0; i < gb; ++i) if (h_b[i].t_pre) t0 = std::min(t0, h_b[i].t_pre);

                unsigned long long b_first = ~0ull, b_last = 0;
                for (int i = 0; i < gb; ++i) {
                    b_first = std::min(b_first, h_b[i].t_pre);
                    b_last  = std::max(b_last,  h_b[i].t_exit);
                }
                const double span_us  = (b_last - b_first) / 1e3;
                const double first_us = (b_first - t0) / 1e3;

                fprintf(trials, "%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.3f,%.3f\n",
                        late_bps, delay_us, rep, ga, gb, num_sms,
                        ga ? ms_a : 0.f, ms_b, ga ? off : 0.f, span_us, first_us);
                if (ga) dump_recs(ctas, "late",  h_a, ga, late_bps, delay_us, rep, t0);
                dump_recs(ctas, "plain", h_b, gb, late_bps, delay_us, rep, t0);

                if (rep == reps - 1)
                    fprintf(stderr, "  late_bps=%2d delay=%2d us: late=%.3f ms plain=%.3f ms  "
                                    "plain_span=%.1f us  plain_first_start=%.1f us after t0\n",
                            late_bps, delay_us, ga ? ms_a : 0.f, ms_b, span_us, first_us);
            }
        }
    }

    fclose(trials);
    fclose(ctas);
    fprintf(stderr, "# wrote %s, %s\n", out_path("cross_trials.csv").c_str(),
            out_path("cross_ctas.csv").c_str());

    CUDA_CHECK(cudaEventDestroy(a0)); CUDA_CHECK(cudaEventDestroy(a1));
    CUDA_CHECK(cudaEventDestroy(b0)); CUDA_CHECK(cudaEventDestroy(b1));
    CUDA_CHECK(cudaStreamDestroy(s1)); CUDA_CHECK(cudaStreamDestroy(s2));
    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
}

// Skew relinquish on SMs where (smid & mask) == match.
//   EVEN   : mask = 1,   match = 0
//   ODD    : mask = 1,   match = 1
//   SINGLE : mask = ~0u, match = target_smid
// alloc is present in the binary but never executed (skew_ns >= 0 always).
__global__ void __launch_bounds__(32)
tmem_probe_skew_sel(Rec* out, unsigned long long hold, int skew_ns,
                    uint32_t mask, uint32_t match) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (skew_ns < 0) { tmem_alloc<32>(slot); r.addr = read_tmem_base(&tmem_base); }
    if ((r.smid & mask) == match) spin_ns((unsigned long long)skew_ns);
    tmem_relinquish();                         r.t_rel = now();
    hold_ns(hold);
    if (skew_ns < 0) tmem_dealloc<32>(r.addr);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

static void run_tpc_skew(int blocks_per_sm, int reps) {
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    const int grid = blocks_per_sm * num_sms;
    const unsigned long long hold = 50'000ull;           // W = 50 us

    int occ = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, tmem_probe_skew_sel, 32, 0));
    fprintf(stderr, "# tpc_skew: grid=%d (%d x %d SMs), occupancy=%d blocks/SM\n",
            grid, blocks_per_sm, num_sms, occ);

    Rec* d_rec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rec, grid * sizeof(Rec)));
    std::vector<Rec> h(grid);

    FILE* ctas   = open_csv(out_path("tpc_skew_ctas.csv").c_str());
    FILE* trials = open_csv(out_path("tpc_skew_trials.csv").c_str());
    fprintf(ctas,   "pattern,target,skew_ns,rep,block,smid,skewed,t_pre,t_rel,t_exit\n");
    fprintf(trials, "pattern,target,skew_ns,rep,grid,blocks_per_sm,num_sms,occupancy,ms\n");

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    auto launch_and_dump = [&](const char* pat, int target, int skew,
                               uint32_t mask, uint32_t match, int rep) {
        CUDA_CHECK(cudaMemset(d_rec, 0, grid * sizeof(Rec)));
        CUDA_CHECK(cudaEventRecord(e0));
        tmem_probe_skew_sel<<<grid, 32>>>(d_rec, hold, skew, mask, match);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        CUDA_CHECK(cudaMemcpy(h.data(), d_rec, grid * sizeof(Rec), cudaMemcpyDeviceToHost));

        unsigned long long t0 = ~0ull;
        for (auto& r : h) t0 = std::min(t0, r.t_pre);
        fprintf(trials, "%s,%d,%d,%d,%d,%d,%d,%d,%.6f\n",
                pat, target, skew, rep, grid, blocks_per_sm, num_sms, occ, ms);
        for (int b = 0; b < grid; ++b) {
            const Rec& r = h[b];
            const int skewed = ((r.smid & mask) == match) ? 1 : 0;
            fprintf(ctas, "%s,%d,%d,%d,%d,%u,%d,%llu,%lld,%llu\n",
                    pat, target, skew, rep, b, r.smid, skewed,
                    r.t_pre - t0,
                    r.t_rel ? (long long)(r.t_rel - t0) : -1LL,
                    r.t_exit - t0);
        }
    };

    // warm-up
    tmem_probe_skew_sel<<<grid, 32>>>(d_rec, hold, 0, 1u, 0u);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // (1) parity sweep: EVEN = your experiment, ODD = mirror control
    for (int skew : {0, 100, 300, 1000, 2000})
        for (int rep = 0; rep < reps; ++rep) {
            launch_and_dump("EVEN", -1, skew, 1u, 0u, rep);
            launch_and_dump("ODD",  -1, skew, 1u, 1u, rep);
        }

    // (2) single-SM map: who gets dragged when only SM s is slow?
    const int map_skew = 2000;
    for (int s = 0; s < num_sms; ++s)
        for (int rep = 0; rep < std::max(1, reps / 2); ++rep)
            launch_and_dump("SINGLE", s, map_skew, ~0u, (uint32_t)s, rep);

    fclose(ctas);
    fclose(trials);
    fprintf(stderr, "# wrote %s, %s\n", out_path("tpc_skew_ctas.csv").c_str(),
            out_path("tpc_skew_trials.csv").c_str());
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaFree(d_rec));
}

__global__ void __launch_bounds__(32)
ping(volatile unsigned long long* flag, unsigned long long* t_write,
     unsigned long long* t_seen, uint32_t* sm, int writer) {
    if (threadIdx.x) return;
    sm[blockIdx.x] = get_smid();
    if (blockIdx.x == writer) {
        hold_ns(20'000);                 // let every block start spinning
        unsigned long long t = now();
        *t_write = t;
        __threadfence();
        *flag = 1;
    } else {
        while (*flag == 0) { }
        t_seen[blockIdx.x] = now();
    }
}



static void run_ping() {
    const int G = 148;                    // PLAIN-style kernel: all co-resident
    unsigned long long *flag, *tw, *ts; uint32_t* sm;
    CUDA_CHECK(cudaMalloc(&flag, 8)); CUDA_CHECK(cudaMalloc(&tw, 8));
    CUDA_CHECK(cudaMalloc(&ts, G * 8)); CUDA_CHECK(cudaMalloc(&sm, G * 4));
    std::vector<unsigned long long> hts(G); std::vector<uint32_t> hsm(G); unsigned long long htw;
    printf("writer_sm,reader_sm,delta_ns\n");
    for (int w = 0; w < G; ++w) {
        CUDA_CHECK(cudaMemset(flag, 0, 8));
        ping<<<G, 32>>>(flag, tw, ts, sm, w);
        CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&htw, tw, 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hts.data(), ts, G * 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsm.data(), sm, G * 4, cudaMemcpyDeviceToHost));
        for (int b = 0; b < G; ++b)
            if (b != w) printf("%u,%u,%lld\n", hsm[w], hsm[b], (long long)(hts[b] - htw));
    }
}

// ---- stderr + text-file tee -------------------------------------------------
static void tee(FILE* txt, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
static void tee(FILE* txt, const char* fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    vfprintf(stderr, fmt, ap);
    if (txt) vfprintf(txt, fmt, ap2);
    va_end(ap2);
    va_end(ap);
}

// ---- cudaFuncGetAttributes as a flat array, for easy diffing ---------------
static constexpr int kNumAttrs = 7;
static constexpr const char* kAttrNames[kNumAttrs] = {
    "numRegs", "sharedSizeBytes", "localSizeBytes", "constSizeBytes",
    "maxThreadsPerBlock", "ptxVersion", "binaryVersion",
};
struct AttrVals { long long v[kNumAttrs]; };

template <typename Fn>
static AttrVals func_attrs(Fn fn) {
    cudaFuncAttributes a{};
    CUDA_CHECK(cudaFuncGetAttributes(&a, fn));
    return {{
        a.numRegs,
        static_cast<long long>(a.sharedSizeBytes),
        static_cast<long long>(a.localSizeBytes),
        static_cast<long long>(a.constSizeBytes),
        a.maxThreadsPerBlock,
        a.ptxVersion,
        a.binaryVersion,
    }};
}

// "numRegs:+2 localSizeBytes:+16", or "-" if identical to the reference.
static std::string attr_diff_str(const AttrVals& a, const AttrVals& ref) {
    std::string s;
    for (int i = 0; i < kNumAttrs; ++i) {
        const long long d = a.v[i] - ref.v[i];
        if (d == 0) continue;
        if (!s.empty()) s += ' ';
        s += kAttrNames[i];
        s += ':';
        s += (d > 0 ? "+" : "") + std::to_string(d);
    }
    return s.empty() ? "-" : s;
}

// Lower bound on observed max_live_per_sm if the API's occ_limit were true:
// if all CTAs can be co-resident (and hold is long), pigeonhole puts at least
// ceil(grid/num_sms) on some SM; it can never exceed occ.
static int expected_live(int occ, int grid, int num_sms) {
    return std::min(occ, (grid + num_sms - 1) / num_sms);
}

// Flags disagreement between API-predicted occupancy and what we observed.
static const char* occ_check(int occ, int live, int exp_live) {
    if (live > occ)      return "LIVE>OCC";       // more co-resident than API allows
    if (live < exp_live) return "LIVE<EXPECTED";  // gated below API prediction
    return "ok";
}

// ---- the harness ------------------------------------------------------------
static void run_isolate(int grid, int hold_us, int reps) {
    if (grid <= 0 || hold_us < 0 || reps <= 0) {
        fprintf(stderr, "run_isolate: need grid > 0, hold_us >= 0, reps > 0\n");
        exit(EXIT_FAILURE);
    }

    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));

    // Locate the reference variant; its attributes are needed before the loop.
    const Variant* ref = nullptr;
    for (const Variant& v : kIsolateVariants)
        if (std::strcmp(v.name, kIsoRefName) == 0) ref = &v;
    if (!ref) {
        fprintf(stderr, "run_isolate: reference variant %s not in kIsolateVariants\n", kIsoRefName);
        exit(EXIT_FAILURE);
    }
    const AttrVals ref_attrs = func_attrs(ref->fn);

    Rec* d_rec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rec, grid * sizeof(Rec)));
    std::vector<Rec> h_rec(grid);

    const std::string tag      = "grid" + std::to_string(grid) + "W" + std::to_string(hold_us);
    const std::string csv_path = out_path(("isolate_" + tag + ".csv").c_str());
    const std::string sum_path = out_path(("isolate_summary_" + tag + ".csv").c_str());
    const std::string txt_path = out_path(("isolate_" + tag + ".txt").c_str());
    FILE* csv = open_csv(csv_path.c_str());
    FILE* sum = open_csv(sum_path.c_str());
    FILE* txt = open_csv(txt_path.c_str());
    setvbuf(txt, nullptr, _IOLBF, 0);  // line-buffered: log survives a CUDA_CHECK exit

    tee(txt, "# isolate: grid=%d (%.2f CTAs/SM over %d SMs), hold=%d us, reps=%d\n",
        grid, double(grid) / num_sms, num_sms, hold_us, reps);
    tee(txt, "# run dir: %s\n", run_dir().c_str());
    tee(txt, "#   per-block: %s\n#   summary:   %s\n#   log:       %s\n",
        csv_path.c_str(), sum_path.c_str(), txt_path.c_str());

    // Per-block CSV: identical schema to run_probe so existing scripts work.
    // Times are ns, normalized per launch to min(t_pre). Empty = event not in this mode.
    fprintf(csv, "exp,variant,ncols,hold_us,grid,rep,block,smid,"
                 "t_pre,t_alloc,t_rel,t_del,t_exit,addr\n");

    // Summary CSV: one row per (variant, rep).
    fprintf(sum, "variant,rep,grid,hold_us,num_sms,occ_limit,max_live_per_sm,"
                 "overlap_pairs,span_us");
    for (const char* n : kAttrNames) fprintf(sum, ",%s", n);
    for (const char* n : kAttrNames) fprintf(sum, ",diff_%s", n);
    fprintf(sum, ",exp_live,check\n");

    struct Agg {
        const Variant* v;
        int occ;
        int exp_live;
        AttrVals attrs;
        int live_min = INT_MAX, live_max = 0;
        double span_sum = 0.0;
        bool any_mismatch = false;
    };
    std::vector<Agg> aggs;

    for (const Variant& v : kIsolateVariants) {
        int occ = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, v.fn, 32, 0));
        const AttrVals attrs = func_attrs(v.fn);
        const int exp_live   = expected_live(occ, grid, num_sms);
        Agg agg{&v, occ, exp_live, attrs};

        // Warm-up (clocks, lazy module loading). arm = 0 always.
        v.fn<<<grid, 32>>>(d_rec, 10'000ull, 0);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int rep = 0; rep < reps; ++rep) {
            CUDA_CHECK(cudaMemset(d_rec, 0, grid * sizeof(Rec)));
            v.fn<<<grid, 32>>>(d_rec, 1000ull * hold_us, 0);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, grid * sizeof(Rec),
                                  cudaMemcpyDeviceToHost));

            unsigned long long t0 = ~0ull, t1 = 0;
            for (const Rec& r : h_rec) { t0 = std::min(t0, r.t_pre); t1 = std::max(t1, r.t_exit); }

            for (int b = 0; b < grid; ++b) {
                const Rec& r = h_rec[b];
                fprintf(csv, "%s,%s,%d,%d,%d,%d,%d,%u", v.exp, v.name, v.ncols, hold_us,
                        grid, rep, b, r.smid);
                put_t(csv, r.t_pre, t0);  put_t(csv, r.t_alloc, t0); put_t(csv, r.t_rel, t0);
                put_t(csv, r.t_del, t0);  put_t(csv, r.t_exit, t0);
                if (r.addr != kNoAddr) fprintf(csv, ",0x%x\n", r.addr);
                else                   fprintf(csv, ",\n");
            }

            long long pairs; int max_conc;
            overlap_stats(h_rec, pairs, max_conc);
            const double span_us = (t1 - t0) / 1e3;
            const char*  check   = occ_check(occ, max_conc, exp_live);

            fprintf(sum, "%s,%d,%d,%d,%d,%d,%d,%lld,%.3f",
                    v.name, rep, grid, hold_us, num_sms, occ, max_conc, pairs, span_us);
            for (int i = 0; i < kNumAttrs; ++i) fprintf(sum, ",%lld", attrs.v[i]);
            for (int i = 0; i < kNumAttrs; ++i) fprintf(sum, ",%lld", attrs.v[i] - ref_attrs.v[i]);
            fprintf(sum, ",%d,%s\n", exp_live, check);

            tee(txt, "[%s] %-16s ncols=%3d rep=%d  occ_limit=%2d  overlap_pairs=%7lld  "
                     "max_live_per_sm=%2d  exp_live=%2d  span=%.1f us  %s\n",
                v.exp, v.name, v.ncols, rep, occ, pairs, max_conc, exp_live, span_us, check);

            agg.live_min      = std::min(agg.live_min, max_conc);
            agg.live_max      = std::max(agg.live_max, max_conc);
            agg.span_sum     += span_us;
            agg.any_mismatch |= (std::strcmp(check, "ok") != 0);
        }
        aggs.push_back(agg);
    }

    // ---- compact summary table ----------------------------------------------
    tee(txt, "\n# summary vs %s  (grid=%d, hold=%d us, %d SMs, %d reps)\n",
        kIsoRefName, grid, hold_us, num_sms, reps);
    tee(txt, "%-16s %4s %9s %8s %13s  %-13s  %s\n",
        "variant", "occ", "max_live", "exp_live", "mean_span_us", "check", "attr_diffs");
    for (const Agg& a : aggs) {
        char live[32];
        if (a.live_min == a.live_max) snprintf(live, sizeof live, "%d", a.live_max);
        else                          snprintf(live, sizeof live, "%d-%d", a.live_min, a.live_max);
        tee(txt, "%-16s %4d %9s %8d %13.1f  %-13s  %s\n",
            a.v->name, a.occ, live, a.exp_live, a.span_sum / reps,
            a.any_mismatch ? "MISMATCH" : "ok",
            attr_diff_str(a.attrs, ref_attrs).c_str());
    }

    fclose(csv);
    fclose(sum);
    tee(txt, "# wrote %s\n# wrote %s\n# wrote %s\n",
        csv_path.c_str(), sum_path.c_str(), txt_path.c_str());
    fclose(txt);
    CUDA_CHECK(cudaFree(d_rec));
}

#include <algorithm>
#include <chrono>
#include <thread>
#include <unordered_map>

struct Launch {
    const char* role;      // "A", "B", "C"
    const char* name;
    ProbeKernel fn;
    int grid_per_sm;       // grid = grid_per_sm * num_sms
    int hold_us;
    int stream;            // 0 or 1; same-stream launches are ordered
};

struct Scenario {
    const char* name;
    const char* question;
    int n;
    Launch l[3];
};

// A always holds for 10 ms with one CTA per SM. Others are launched ~2 ms later.
static const Scenario kScenarios[] = {
    {"X0_PLAIN_PLAIN", "positive control: do two kernels co-reside on an SM at all?", 2, {
        {"A", "NO_TCGEN05_PLAIN", tmem_probe<NO_TCGEN05, 0>,      1, 10000, 0},
        {"B", "NO_TCGEN05_PLAIN", tmem_probe<NO_TCGEN05, 0>,      4,  1000, 1}}},
    {"X1_CHARGED_PLAIN", "does a permit holder block an uncharged kernel?", 2, {
        {"A", "DORMANT",          tmem_probe_dormant,             1, 10000, 0},
        {"B", "NO_TCGEN05_PLAIN", tmem_probe<NO_TCGEN05, 0>,      4,  1000, 1}}},
    {"X2_CHARGED_CHARGED", "is the gate SM-wide across different charged kernels?", 2, {
        {"A", "DORMANT",          tmem_probe_dormant,             1, 10000, 0},
        {"B", "DORMANT_N64",      tmem_probe_dormant_n<64>,       1,  1000, 1}}},
    // Run last (or alone): if the pool is over-credited, it might persist.
    {"X3_OVERCREDIT", "does an uncharged relinquish (VRC init 0) credit the SM pool?", 3, {
        {"A", "DORMANT",          tmem_probe_dormant,             1, 10000, 0},
        {"B", "RELINQUISH_ONLY",  tmem_probe<RELINQUISH_ONLY, 0>, 4,   100, 1},
        {"C", "DORMANT_N64",      tmem_probe_dormant_n<64>,       1,  1000, 1}}},
    {"X4_RELEASED_CHARGED", "does a relinquished permit admit a different charged kernel?", 2, {
        {"A", "DORMANT_REL",  tmem_probe_dormant_rel,    1, 10000, 0},
        {"B", "DORMANT_N64",  tmem_probe_dormant_n<64>,  1,  1000, 1}}},
};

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

static double median(std::vector<double> x) {
    if (x.empty()) return 0.0;
    std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end());
    return x[x.size() / 2];
}

struct CrossStats {
    int n = 0;                 // CTAs of this kernel
    int coresident = 0;        // CTAs whose lifetime overlapped A's window on the same SM
    int sms_with_overlap = 0;
    double med_start_vs_Aend_us = 0;  // t_pre - A_end on same SM; negative = started while A alive
};

static CrossStats cross_vs_A(const std::unordered_map<uint32_t, SmWindow>& A,
                             const std::vector<Rec>& X) {
    CrossStats s; s.n = int(X.size());
    std::unordered_map<uint32_t, int> per_sm;
    std::vector<double> d;
    for (const Rec& r : X) {
        auto it = A.find(r.smid);
        if (it == A.end()) continue;  // SM never hosted A
        const SmWindow& w = it->second;
        d.push_back(double((long long)(r.t_pre - w.end)) / 1e3);
        if (r.t_pre < w.end && w.start < r.t_exit) { ++s.coresident; ++per_sm[r.smid]; }
    }
    s.sms_with_overlap = int(per_sm.size());
    s.med_start_vs_Aend_us = median(d);
    return s;
}

static void run_concurrent(int reps, const char* only /* nullptr = all */) {
    int num_sms = 0, conc = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&conc, cudaDevAttrConcurrentKernels, 0));
    if (!conc) { fprintf(stderr, "# device lacks concurrent kernels; skipping X\n"); return; }

    cudaStream_t s[2];
    for (auto& st : s) CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    const std::string csv_path = out_path("concurrent");
    FILE* csv = open_csv(csv_path.c_str());
    fprintf(csv, "scenario,role,kernel,grid,hold_us,rep,block,smid,"
                 "t_pre,t_alloc,t_rel,t_del,t_exit\n");

    for (const Scenario& sc : kScenarios) {
        if (only && strcmp(only, sc.name) != 0) continue;
        fprintf(stderr, "# %s: %s\n", sc.name, sc.question);

        Rec* d[3] = {}; std::vector<Rec> h[3]; int grid[3];
        for (int i = 0; i < sc.n; ++i) {
            grid[i] = sc.l[i].grid_per_sm * num_sms;
            CUDA_CHECK(cudaMalloc(&d[i], grid[i] * sizeof(Rec)));
            h[i].resize(grid[i]);
            // Warm-up: forces lazy module loading, which could otherwise
            // serialize the first timed launch.
            sc.l[i].fn<<<grid[i], 32>>>(d[i], 10'000ull, 0);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int rep = 0; rep < reps; ++rep) {
            for (int i = 0; i < sc.n; ++i)
                CUDA_CHECK(cudaMemset(d[i], 0, grid[i] * sizeof(Rec)));
            CUDA_CHECK(cudaDeviceSynchronize());

            for (int i = 0; i < sc.n; ++i) {
                const Launch& L = sc.l[i];
                L.fn<<<grid[i], 32, 0, s[L.stream]>>>(d[i], 1000ull * L.hold_us, 0);
                CUDA_CHECK(cudaGetLastError());
                // Let A become fully resident before launching anything else.
                if (i == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int i = 0; i < sc.n; ++i)
                CUDA_CHECK(cudaMemcpy(h[i].data(), d[i], grid[i] * sizeof(Rec),
                                      cudaMemcpyDeviceToHost));

            // ---- sanity checks: A started first, and A covers every SM once
            unsigned long long t0 = ~0ull, a_last_start = 0, others_first = ~0ull;
            for (int i = 0; i < sc.n; ++i)
                for (const Rec& r : h[i]) {
                    t0 = std::min(t0, r.t_pre);
                    if (i == 0) a_last_start = std::max(a_last_start, r.t_pre);
                    else        others_first = std::min(others_first, r.t_pre);
                }
            auto A = windows_by_sm(h[0]);
            int a_multi = 0;
            for (auto& kv : A) a_multi += (kv.second.n > 1);
            const bool order_ok = a_last_start < others_first;
            const bool cover_ok = int(A.size()) == num_sms && a_multi == 0;

            // ---- CSV
            for (int i = 0; i < sc.n; ++i)
                for (int b = 0; b < grid[i]; ++b) {
                    const Rec& r = h[i][b];
                    fprintf(csv, "%s,%s,%s,%d,%d,%d,%d,%u", sc.name, sc.l[i].role,
                            sc.l[i].name, grid[i], sc.l[i].hold_us, rep, b, r.smid);
                    put_t(csv, r.t_pre, t0); put_t(csv, r.t_alloc, t0); put_t(csv, r.t_rel, t0);
                    put_t(csv, r.t_del, t0); put_t(csv, r.t_exit, t0);
                    fprintf(csv, "\n");
                }

            // ---- per-kernel co-residency with A
            fprintf(stderr, "[%s] rep=%d  A: sms=%zu/%d multi=%d  order=%s cover=%s\n",
                    sc.name, rep, A.size(), num_sms, a_multi,
                    order_ok ? "ok" : "WARN", cover_ok ? "ok" : "WARN");
            for (int i = 1; i < sc.n; ++i) {
                CrossStats c = cross_vs_A(A, h[i]);
                fprintf(stderr, "    %s %-18s n=%5d  coresident_with_A=%5d (%5.1f%%)  "
                                "sms_overlap=%3d/%d  median(t_pre - A_end)=%+9.1f us\n",
                        sc.l[i].role, sc.l[i].name, c.n, c.coresident,
                        100.0 * c.coresident / std::max(c.n, 1),
                        c.sms_with_overlap, num_sms, c.med_start_vs_Aend_us);
            }

            // ---- X3 only: did C co-reside on the SMs that received B's relinquishes?
            if (sc.n == 3) {
                std::unordered_map<uint32_t, int> credits;  // B relinquishes inside A's window
                for (const Rec& r : h[1]) {
                    auto it = A.find(r.smid);
                    if (it != A.end() && r.t_rel && r.t_rel < it->second.end) ++credits[r.smid];
                }
                int c_hit = 0; double cred_hit = 0, cred_miss = 0; int n_miss = 0;
                for (auto& kv : A) {
                    const uint32_t sm = kv.first;
                    bool c_co = false;
                    for (const Rec& r : h[2])
                        if (r.smid == sm && r.t_pre < kv.second.end) { c_co = true; break; }
                    if (c_co) { ++c_hit; cred_hit += credits[sm]; }
                    else      { ++n_miss; cred_miss += credits[sm]; }
                }
                fprintf(stderr, "    X3: SMs where C co-resided with A: %d/%d  "
                                "mean B relinquishes on those SMs=%.2f, on others=%.2f\n",
                        c_hit, num_sms, c_hit ? cred_hit / c_hit : 0.0,
                        n_miss ? cred_miss / n_miss : 0.0);
            }
        }
        for (int i = 0; i < sc.n; ++i) CUDA_CHECK(cudaFree(d[i]));
    }

    // ---- post-check: is a lone charged kernel still gated to 1 CTA/SM?
    // If X3 over-credited a persistent pool, this would show it.
    {
        const int g = 2 * num_sms;
        Rec* dp; CUDA_CHECK(cudaMalloc(&dp, g * sizeof(Rec)));
        std::vector<Rec> hp(g);
        tmem_probe_dormant<<<g, 32>>>(dp, 1000ull * 1000, 0);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hp.data(), dp, g * sizeof(Rec), cudaMemcpyDeviceToHost));
        long long pairs; int max_conc;
        overlap_stats(hp, pairs, max_conc);
        fprintf(stderr, "# post-check DORMANT alone: max_live_per_sm=%d overlap_pairs=%lld  %s\n",
                max_conc, pairs, max_conc == 1 ? "ok (still gated)" : "CHANGED: pool state persisted!");
        CUDA_CHECK(cudaFree(dp));
    }

    fclose(csv);
    for (auto& st : s) CUDA_CHECK(cudaStreamDestroy(st));
    fprintf(stderr, "# wrote %s\n", csv_path.c_str());
}

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "# device: %s (sm_%d%d), %d SMs\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major != 10) {
        fprintf(stderr, "tcgen05 needs an sm_10x datacenter Blackwell GPU\n");
        return 1;
    }

    const std::string cmd = argc > 1 ? argv[1] : "probe";
    if (cmd == "probe") {
        int grid    = argc > 2 ? std::atoi(argv[2]) : 768;
        int hold_us = argc > 3 ? std::atoi(argv[3]) : 1000;
        int reps    = argc > 4 ? std::atoi(argv[4]) : 3;
        run_probe(grid, hold_us, reps);
    } else if (cmd == "perf") {
        int bps  = argc > 2 ? std::atoi(argv[2]) : 16;
        int reps = argc > 3 ? std::atoi(argv[3]) : 5;
        run_perf(bps, reps);
    } else if(cmd =="twok"){
        // Stream 1: gated LATE kernel. Stream 2: plain kernel launched shortly after.
        run_cross_kernel(5);
    } else if(cmd == "tpc"){
        int bps  = argc > 2 ? std::atoi(argv[2]) : 16;
        run_tpc_skew(bps, 5);
    }
    else if(cmd == "ping"){
        run_ping();
    }
    else if(cmd == "grun"){
         constexpr std::array<int,4> gridst = {592, 740, 888, 1036};
           constexpr int hold_us = 1000;
           constexpr int reps = 3;

           for (int grid : gridst) {
               run_probe(grid, hold_us, reps);
           }
    }
    else if(cmd == "early"){
        constexpr std::array<int,5> gridst = {64, 72, 76, 100, 148};
          constexpr int hold_us = 1000;
          constexpr int reps = 3;

          for (int grid : gridst) {
              run_probe(grid, hold_us, reps);
          }

    }
    else if(cmd == "isolate"){
        int grid    = argc > 2 ? std::atoi(argv[2]) : 768;
        int hold_us = argc > 3 ? std::atoi(argv[3]) : 1000;
        int reps    = argc > 4 ? std::atoi(argv[4]) : 3;
        run_isolate( grid,  hold_us,  reps);
    }
    else if (cmd == "xf"){
        run_probe(768, 1000, 3);                       // includes experiment F
        run_concurrent(3,  nullptr);  // e.g. ./probe X3_OVERCREDI
    }
    else {
        fprintf(stderr, "usage: %s probe [grid] [hold_us] [reps]\n"
                        "       %s perf  [blocks_per_sm] [reps]\n", argv[0], argv[0]);
        return 1;
    }
    return 0;
}
