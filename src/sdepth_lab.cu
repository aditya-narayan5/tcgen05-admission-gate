// @name:  sdepth_lab
// @arch:  sm_100a
// @flags: -lcuda
//
// sdepth_lab.cu - does a fast SM steal a CTA when the final refill is only s = 2 deep?
//
// Model (blog §3, "How Many SMs Does It Take to Hold Up a GPU?"): kernel = alloc(N) -> relinquish -> spin W -> dealloc, one warp/CTA.
// C = 512/N allocations fit per SM. Round 1 admits C+1 CTAs per SM (the (C+1)th spins holding the permit);
// every later round admits C (C-1 allocate at once + 1 new waiter). With B CTAs/SM on average, the final
// round's fair share is s = (B - (C+1)) mod C.  Measured so far: s = 1 -> no theft (4,736-CTA run, 256 cols);
// s = 3 -> theft (4,736-CTA run, 128 cols, all SMs; cliff-lab GPU 20/SM, 66-73 of 74 SMs); s = 2 never run.
//
// Pre-registered predictions for s = 2 (written before this run):
//   - 4,736-run-like final-round steps (slow 1st step ~1.02 us)  -> fast SMs get +1 (s+1 vs s-1)
//   - cliff-lab-like steady steps (~544 / ~768 ns)          -> no theft (fast 3rd ~1.47 us > slow 2nd ~1.34 us)
//   - either way, s = 2 theft of +1 never costs a round: fast takes s+1 = 3 <= C-1 for every C >= 4.
// Grid: s = 2 at C = 16/8/4 and at several round indices (round 2 vs later rounds), with s = 1 and s = 3
// neighbours on the same GPU in the same process, W = 50 and 20 us, 3 reps, per-CTA traces for every rep.
//
// Mode `hold` (added Dec 30, after the sdepth run, data/sdepth_20261230): the same alloc->relinquish->hold->dealloc kernel with
// the hold done two ways, in one process on one GPU: SPIN = busy-poll %globaltimer (b200_verify perf-cliff, cliff_lab,
// mode `sdepth`), NSLEEP = poll with __nanosleep(256) between reads (hold_ns of tcgen05_probe.cu, which
// produced the 4,736-CTA run, data/followup_20261213/probe_grid4736W1000.csv.gz). W = 50 us and 1 ms. Question: is the ~1.02 us first slow-SM step
// of that run's final refill caused by the nanosleep hold, by the 1 ms W, or by that GPU?
//
// Build: nvcc -std=c++17 -O3 -gencode arch=compute_100a,code=sm_100a src/sdepth_lab.cu -lcuda -o build/sdepth_lab
// Run:   build/sdepth_lab [sdepth|hold]   (default sdepth; outputs to $OUT_DIR, else cwd)
// Die map method and helpers copied verbatim from cliff_lab.cu (Dec 13 run, data/cliff_lab_20261213).

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s:%d %s -> %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e_)); \
    fflush(stderr); _exit(2); } } while (0)

// ------------------------------------------------------------------ device helpers
__device__ __forceinline__ unsigned long long now() {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
}
__device__ __forceinline__ uint32_t get_smid() { uint32_t s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__device__ __forceinline__ uint32_t ld_acq(const uint32_t* p) {
    uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_rel(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void spin_ns(unsigned long long ns) {
    const unsigned long long t0 = now(); while (now() - t0 < ns) { } __syncwarp();
}
__device__ __forceinline__ void hold_ns(unsigned long long ns) {     // verbatim from tcgen05_probe.cu
    const unsigned long long t0 = now();
    while (now() - t0 < ns) __nanosleep(256);
    __syncwarp();
}
template <int NCOLS> __device__ __forceinline__ void tmem_alloc_1cta(uint32_t s) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(s), "r"(NCOLS) : "memory");
}
template <int NCOLS> __device__ __forceinline__ void tmem_dealloc_1cta(uint32_t a) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(a), "r"(NCOLS) : "memory");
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

// ------------------------------------------------------------------ stage die: ping-pong kernel (as in part2_lab.cu)
// SM a and SM b bounce one flag `rounds` times; RTT in SM-a clock cycles. The RTT is short (~1.9k clk) only
// when a, b AND the flag's L2 slice are on the same die, so a flag slot on die X classifies SMs vs an anchor on X.
__device__ __forceinline__ unsigned long long now_clk() {
    unsigned long long c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c;
}
__global__ void __launch_bounds__(32)
k_die_ping(uint32_t* flag, uint32_t sm_a, uint32_t sm_b, int rounds, unsigned long long* out_clk, int* out_ok) {
    if (threadIdx.x != 0) return;
    const uint32_t sm = get_smid();
    if (sm != sm_a && sm != sm_b) return;
    const unsigned long long timeout = 40'000'000ull;   // ~20 ms cap per wait
    if (sm == sm_a) {
        unsigned long long ts = now_clk();
        while (ld_acq(flag) != 1u) { if (now_clk() - ts > timeout) { *out_ok = 0; return; } }
        const unsigned long long c0 = now_clk();
        for (int r = 1; r <= rounds; ++r) {
            st_rel(flag, uint32_t(2 * r));
            const unsigned long long w0 = now_clk();
            while (ld_acq(flag) != uint32_t(2 * r + 1)) { if (now_clk() - w0 > timeout) { *out_ok = 0; return; } }
        }
        *out_clk = now_clk() - c0; *out_ok = 1;
    } else {
        st_rel(flag, 1u);
        for (int r = 1; r <= rounds; ++r) {
            const unsigned long long w0 = now_clk();
            while (ld_acq(flag) != uint32_t(2 * r)) { if (now_clk() - w0 > timeout) return; }
            st_rel(flag, uint32_t(2 * r + 1));
        }
    }
}

// ------------------------------------------------------------------ stage cliff: kernels (as in b200_verify.cu)
struct Rec { unsigned long long t_pre, t_alloc, t_rel, t_exit; uint32_t smid, addr; };
constexpr uint32_t kNoAddr = 0xFFFFFFFFu;

template <int NCOLS>
__global__ void __launch_bounds__(32) k_early_spin(Rec* out, unsigned long long hold, int) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    tmem_alloc_1cta<NCOLS>(slot);
    r.addr = read_tmem_base(&tmem_base); r.t_alloc = now();
    tmem_relinquish_1cta(); r.t_rel = now();
    spin_ns(hold);
    tmem_dealloc_1cta<NCOLS>(r.addr);
    r.t_exit = now();
    if (threadIdx.x == 0) out[blockIdx.x] = r;
}

template <int NCOLS>
__global__ void __launch_bounds__(32) k_early_nsleep(Rec* out, unsigned long long hold, int) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    tmem_alloc_1cta<NCOLS>(slot);
    r.addr = read_tmem_base(&tmem_base); r.t_alloc = now();
    tmem_relinquish_1cta(); r.t_rel = now();
    hold_ns(hold);
    tmem_dealloc_1cta<NCOLS>(r.addr);
    r.t_exit = now();
    if (threadIdx.x == 0) out[blockIdx.x] = r;
}

// ------------------------------------------------------------------ host helpers
static fs::path out_dir() {
    // Output directory: $OUT_DIR if set (created if missing), else the current directory.
    static const fs::path dir = [] {
        std::error_code ec;
        if (const char* d = std::getenv("OUT_DIR"); d && *d) { fs::create_directories(d, ec); return fs::path(d); }
        return fs::current_path(ec);
    }();
    return dir;
}
static FILE* openf(const char* name) {
    std::string p = (out_dir() / name).string();
    FILE* f = fopen(p.c_str(), "w"); if (!f) { perror(p.c_str()); _exit(3); } return f;
}
template <typename Fn> static int run_isolated(const char* label, int timeout_s, Fn&& fn) {
    fflush(stdout); fflush(stderr);
    pid_t pid = fork();
    if (pid == 0) { fn(); fflush(stdout); fflush(stderr); _exit(0); }
    auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    int st = 0;
    while (true) {
        if (waitpid(pid, &st, WNOHANG) == pid) return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
        if (std::chrono::steady_clock::now() >= dl) {
            fprintf(stderr, "[ISOLATED] %s TIMEOUT -> SIGKILL\n", label);
            kill(pid, SIGKILL); waitpid(pid, &st, 0); return 124;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}
static int num_sms() { int n = 0; CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0)); return n; }

// ------------------------------------------------------------------ stage die
static std::map<uint32_t, int> g_die;   // smid -> 0 (anchor's die) / 1 (remote die)

static bool stage_die() {
    const int nsm = num_sms();
    const int n_slots = 128; const size_t stride_u32 = 1024;       // 4 KiB apart -> L2 slices on both dies
    uint32_t* d_pool; unsigned long long* d_clk; int* d_ok;
    CUDA_CHECK(cudaMalloc(&d_pool, n_slots * stride_u32 * 4)); CUDA_CHECK(cudaMalloc(&d_clk, 8)); CUDA_CHECK(cudaMalloc(&d_ok, 4));
    auto ping = [&](int slot, int a, int b) -> double {
        const int rounds = 32;
        uint32_t* flg = d_pool + slot * stride_u32;
        CUDA_CHECK(cudaMemset(flg, 0, 4)); CUDA_CHECK(cudaMemset(d_clk, 0, 8)); CUDA_CHECK(cudaMemset(d_ok, 0, 4));
        k_die_ping<<<nsm, 32>>>(flg, uint32_t(a), uint32_t(b), rounds, d_clk, d_ok);
        CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        unsigned long long c = 0; int ok = 0;
        CUDA_CHECK(cudaMemcpy(&c, d_clk, 8, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(&ok, d_ok, 4, cudaMemcpyDeviceToHost));
        return ok ? double(c) / rounds : -1.0;
    };
    // A slot is "local to anchor A" if A's RTT to a spread of probe SMs is bimodal (some < 2400, some > 2600 clk).
    auto find_local_slot = [&](int anchor) -> int {
        for (int sl = 0; sl < n_slots; ++sl) {
            double lo = 1e18, hi = 0;
            for (int k = 1; k <= 8; ++k) {
                const int peer = (anchor + k * (nsm / 9)) % nsm;
                const double r = ping(sl, anchor, peer);
                if (r > 0) { lo = std::min(lo, r); hi = std::max(hi, r); }
            }
            if (lo < 2400.0 && hi > 2600.0) return sl;
        }
        return -1;
    };
    auto sweep = [&](int anchor, int slot, std::vector<double>& rtt) {
        rtt.assign(nsm, -1.0);
        for (int s = 0; s < nsm; ++s) rtt[s] = (s == anchor) ? 0.0 : ping(slot, anchor, s);
    };
    const int anchor_a = 0;
    const int slot_a = find_local_slot(anchor_a);
    if (slot_a < 0) { printf("[DIE] no local slot for anchor %d\n", anchor_a); return false; }
    std::vector<double> ra; sweep(anchor_a, slot_a, ra);
    int anchor_b = -1;
    for (int s = 0; s < nsm; ++s) if (ra[s] > 2600.0) { anchor_b = s; break; }
    if (anchor_b < 0) { printf("[DIE] no far SM found\n"); return false; }
    const int slot_b = find_local_slot(anchor_b);
    if (slot_b < 0) { printf("[DIE] no local slot for anchor %d\n", anchor_b); return false; }
    std::vector<double> rb; sweep(anchor_b, slot_b, rb);
    CUDA_CHECK(cudaFree(d_pool)); CUDA_CHECK(cudaFree(d_clk)); CUDA_CHECK(cudaFree(d_ok));

    g_die.clear();
    FILE* f = openf("die_map.csv");
    fprintf(f, "smid,rtt_anchorA_clk,rtt_anchorB_clk,die\n");
    int n0 = 0, n1 = 0, amb = 0;
    for (int s = 0; s < nsm; ++s) {
        const bool near_a = ra[s] >= 0 && ra[s] < 2400.0, near_b = rb[s] >= 0 && rb[s] < 2400.0;
        int die = (near_a && !near_b) ? 0 : (near_b && !near_a) ? 1 : -1;
        if (die == 0) ++n0; else if (die == 1) ++n1; else ++amb;
        g_die[uint32_t(s)] = die;
        fprintf(f, "%d,%.1f,%.1f,%d\n", s, ra[s], rb[s], die);
    }
    fclose(f);
    printf("[DIE] anchorA smid=%d slot=%d  anchorB smid=%d slot=%d  ->  die0 %d SMs, die1 %d SMs, ambiguous %d\n",
           anchor_a, slot_a, anchor_b, slot_b, n0, n1, amb);
    return amb == 0;
}

// ------------------------------------------------------------------ stage sdepth
struct Cfg { const char* name; int ncols; void (*fn)(Rec*, unsigned long long, int); int bps; };
static void run_cfgs(const Cfg* cfgs, int ncfg, const std::vector<int>& w_list, const char* prefix);
static void stage_sdepth() {
    // s = (bps - (C+1)) mod C ; round index of the final refill in the comment
    const Cfg cfgs[] = {
        {"EARLY_32",  32, k_early_spin<32>, 18},   // C=16 s=1 r2
        {"EARLY_32",  32, k_early_spin<32>, 19},   // C=16 s=2 r2
        {"EARLY_32",  32, k_early_spin<32>, 20},   // C=16 s=3 r2 (cliff-lab repeat)
        {"EARLY_32",  32, k_early_spin<32>, 35},   // C=16 s=2 r3
        {"EARLY_32",  32, k_early_spin<32>, 36},   // C=16 s=3 r3
        {"EARLY_64",  64, k_early_spin<64>, 10},   // C=8  s=1 r2
        {"EARLY_64",  64, k_early_spin<64>, 11},   // C=8  s=2 r2
        {"EARLY_64",  64, k_early_spin<64>, 12},   // C=8  s=3 r2
        {"EARLY_64",  64, k_early_spin<64>, 19},   // C=8  s=2 r3
        {"EARLY_64",  64, k_early_spin<64>, 27},   // C=8  s=2 r4
        {"EARLY_64",  64, k_early_spin<64>, 28},   // C=8  s=3 r4
        {"EARLY_128", 128, k_early_spin<128>, 6},  // C=4  s=1 r2
        {"EARLY_128", 128, k_early_spin<128>, 7},  // C=4  s=2 r2
        {"EARLY_128", 128, k_early_spin<128>, 8},  // C=4  s=3 r2
        {"EARLY_128", 128, k_early_spin<128>, 11}, // C=4  s=2 r3
        {"EARLY_128", 128, k_early_spin<128>, 30}, // C=4  s=1 r8
        {"EARLY_128", 128, k_early_spin<128>, 31}, // C=4  s=2 r8
        {"EARLY_128", 128, k_early_spin<128>, 32}, // C=4  s=3 r8 (4736-grid analogue at W=50)
    };
    run_cfgs(cfgs, int(sizeof(cfgs) / sizeof(cfgs[0])), {50, 20}, "sdepth");
}

static void stage_hold() {
    const Cfg cfgs[] = {
        {"SPIN_32",    32, k_early_spin<32>, 19},    {"NSLEEP_32",   32, k_early_nsleep<32>, 19},    // C=16 s=2
        {"SPIN_32",    32, k_early_spin<32>, 32},    {"NSLEEP_32",   32, k_early_nsleep<32>, 32},    // C=16 s=15 (4,736-CTA run, 32 cols)
        {"SPIN_64",    64, k_early_spin<64>, 11},    {"NSLEEP_64",   64, k_early_nsleep<64>, 11},    // C=8  s=2
        {"SPIN_128",  128, k_early_spin<128>, 30},   {"NSLEEP_128", 128, k_early_nsleep<128>, 30},   // C=4  s=1
        {"SPIN_128",  128, k_early_spin<128>, 31},   {"NSLEEP_128", 128, k_early_nsleep<128>, 31},   // C=4  s=2
        {"SPIN_128",  128, k_early_spin<128>, 32},   {"NSLEEP_128", 128, k_early_nsleep<128>, 32},   // C=4  s=3 (4,736-CTA run, 128 cols)
    };
    run_cfgs(cfgs, int(sizeof(cfgs) / sizeof(cfgs[0])), {50, 1000}, "hold");
}

static void run_cfgs(const Cfg* cfgs, int ncfg, const std::vector<int>& w_list, const char* prefix) {
    const int nsm = num_sms();
    const int reps = 3;
    int max_bps = 0; for (int i = 0; i < ncfg; ++i) max_bps = std::max(max_bps, cfgs[i].bps);
    Rec* d = nullptr; CUDA_CHECK(cudaMalloc(&d, size_t(max_bps) * nsm * sizeof(Rec)));
    std::vector<Rec> h(size_t(max_bps) * nsm);
    k_early_spin<32><<<nsm, 32>>>(d, 1000ull, 0); k_early_spin<64><<<nsm, 32>>>(d, 1000ull, 0);
    k_early_spin<128><<<nsm, 32>>>(d, 1000ull, 0);                                   // warmup
    k_early_nsleep<32><<<nsm, 32>>>(d, 1000ull, 0); k_early_nsleep<64><<<nsm, 32>>>(d, 1000ull, 0);
    k_early_nsleep<128><<<nsm, 32>>>(d, 1000ull, 0);
    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    FILE* fs_ = openf((std::string(prefix) + "_summary.csv").c_str());
    fprintf(fs_, "variant,ncols,C,bps,s,work_us,rep,span_us,max_ctas_per_sm,min_ctas_per_sm,die0_mean_ctas,die1_mean_ctas,"
                 "max_live_per_sm,max_alloc_wait_us,n_bad_addr\n");
    FILE* fc = openf((std::string(prefix) + "_ctas.csv").c_str());
    fprintf(fc, "variant,ncols,bps,work_us,rep,block,smid,die,t_pre_ns,t_alloc_ns,t_rel_ns,t_exit_ns\n");
    for (int ci = 0; ci < ncfg; ++ci) for (int w : w_list) for (int rep = 0; rep < reps; ++rep) {
        const Cfg& c = cfgs[ci];
        const int C = 512 / c.ncols, s = (c.bps - (C + 1)) % C;
        const int grid = c.bps * nsm;
        CUDA_CHECK(cudaMemset(d, 0, size_t(grid) * sizeof(Rec)));
        c.fn<<<grid, 32>>>(d, 1000ull * w, 0);
        CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h.data(), d, size_t(grid) * sizeof(Rec), cudaMemcpyDeviceToHost));
        unsigned long long t0 = ~0ull, tend = 0; long long maxwait = 0; int nbad = 0;
        std::map<uint32_t, std::vector<std::pair<unsigned long long, int>>> ev;
        std::map<uint32_t, int> cnt;
        for (int b = 0; b < grid; ++b) {
            const Rec& r = h[b];
            if (r.t_pre == 0 || r.t_exit == 0 || r.addr == kNoAddr) ++nbad;
            t0 = std::min(t0, r.t_pre); tend = std::max(tend, r.t_exit); cnt[r.smid]++;
            ev[r.smid].push_back({r.t_pre, 1}); ev[r.smid].push_back({r.t_exit, -1});
            if (r.t_alloc) maxwait = std::max(maxwait, (long long)(r.t_alloc - r.t_pre));
        }
        int maxlive = 0;
        for (auto& [sm, e] : ev) {
            std::sort(e.begin(), e.end(), [](auto& x, auto& y) { return x.first != y.first ? x.first < y.first : x.second < y.second; });
            int k = 0; for (auto& [t, dd] : e) { k += dd; maxlive = std::max(maxlive, k); }
        }
        int mx = 0, mn = INT_MAX; double s0 = 0, s1 = 0; int k0 = 0, k1 = 0;
        for (auto& [sm, n] : cnt) {
            mx = std::max(mx, n); mn = std::min(mn, n);
            auto it = g_die.find(sm); int die = it == g_die.end() ? -1 : it->second;
            if (die == 0) { s0 += n; ++k0; } else if (die == 1) { s1 += n; ++k1; }
        }
        fprintf(fs_, "%s,%d,%d,%d,%d,%d,%d,%.3f,%d,%d,%.2f,%.2f,%d,%.3f,%d\n", c.name, c.ncols, C, c.bps, s, w, rep,
                double((long long)(tend - t0)) / 1e3, mx, mn, k0 ? s0 / k0 : -1.0, k1 ? s1 / k1 : -1.0, maxlive,
                double(maxwait) / 1e3, nbad);
        for (int b = 0; b < grid; ++b) {
            const Rec& r = h[b];
            auto it = g_die.find(r.smid); int die = it == g_die.end() ? -1 : it->second;
            fprintf(fc, "%s,%d,%d,%d,%d,%d,%u,%d,%lld,%lld,%lld,%lld\n", c.name, c.ncols, c.bps, w, rep, b, r.smid, die,
                    (long long)(r.t_pre - t0), r.t_alloc ? (long long)(r.t_alloc - t0) : -1LL,
                    r.t_rel ? (long long)(r.t_rel - t0) : -1LL, (long long)(r.t_exit - t0));
        }
        printf("[%s] %-10s C=%2d bps=%2d s=%d W=%4d rep=%d span=%8.1f us  ctas/SM max=%2d min=%2d  die0=%.2f die1=%.2f  live=%2d bad=%d\n",
               prefix, c.name, C, c.bps, s, w, rep, double((long long)(tend - t0)) / 1e3, mx, mn,
               k0 ? s0 / k0 : -1.0, k1 ? s1 / k1 : -1.0, maxlive, nbad);
        fflush(stdout);
    }
    fclose(fs_); fclose(fc); cudaFree(d);
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "sdepth";
    printf("# out dir: %s  mode: %s\n", out_dir().c_str(), mode.c_str());
    int rc = run_isolated("die_sdepth", 90, [&] {
        bool ok = stage_die();
        printf("# die ok=%d\n", ok);
        if (mode == "hold") stage_hold(); else stage_sdepth();
    });
    printf("# die_sdepth rc=%d\n", rc);
    printf("# DONE\n");
    return rc;
}
