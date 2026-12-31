// @name:  cliff_lab
// @arch:  sm_100a
// @flags: -lcuda
//
// cliff_lab.cu - three follow-ups to the §4 performance model, on ONE GPU in ONE process:
//
//   die    : map every SM to a die without using any cliff data (method of part2_lab.cu 5a): SM-pair
//            ping-pong RTT through ONE flag is ~1.9k clk only when both SMs and the flag's L2 slice share
//            a die. Find a flag slot local to anchor A (SM 0), sweep all SMs; pick a far SM as anchor B,
//            find its local slot, sweep again. Each SM must be near exactly one anchor.  -> die_map.csv
//   cliff  : the b200_verify perf-cliff kernels (NO_TCGEN05, DORMANT_RELINQUISH, EARLY_32) at
//            12..32 CTAs/SM and W = 5/20/50 us, with per-CTA traces (rep 0), joined to die_map.
//                                                     -> cliff_summary.csv, cliff_ctas.csv
//   vecadd : vec_add gate cost vs CTA shape. GATE 0 = no tcgen05 (VRC 0x00); GATE 1 = a dead
//            `if (arm) tcgen05.alloc` branch, arm = 0 (compiler stamps VRC 0x80, the production
//            trigger, no patching); GATE 2 = GATE 1 + relinquish at entry.         -> vecadd_shapes.csv
//
// Build: nvcc -std=c++17 -O3 -gencode arch=compute_100a,code=sm_100a src/cliff_lab.cu -lcuda -o build/cliff_lab
// Run:   build/cliff_lab [all|die|cliff|vecadd]   (outputs to $OUT_DIR, else cwd)
// Every stage runs in a forked child with a wall-clock timeout; every device spin loop has a bailout.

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

__global__ void __launch_bounds__(32) k_plain_spin(Rec* out, unsigned long long hold, int) {
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    spin_ns(hold);
    r.t_exit = now();
    if (threadIdx.x == 0) out[blockIdx.x] = r;
}
__global__ void __launch_bounds__(32) k_dormant_rel_spin(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (arm) { tmem_alloc_1cta<32>(slot); r.addr = read_tmem_base(&tmem_base); r.t_alloc = now(); }
    tmem_relinquish_1cta(); r.t_rel = now();
    spin_ns(hold);
    if (arm) { tmem_dealloc_1cta<32>(r.addr); }
    r.t_exit = now();
    if (threadIdx.x == 0) out[blockIdx.x] = r;
}
__global__ void __launch_bounds__(32) k_early32_spin(Rec* out, unsigned long long hold, int) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    tmem_alloc_1cta<32>(slot);
    r.addr = read_tmem_base(&tmem_base); r.t_alloc = now();
    tmem_relinquish_1cta(); r.t_rel = now();
    spin_ns(hold);
    tmem_dealloc_1cta<32>(r.addr);
    r.t_exit = now();
    if (threadIdx.x == 0) out[blockIdx.x] = r;
}

// ------------------------------------------------------------------ stage vecadd: kernels
// GATE 0: no tcgen05.  GATE 1: dead alloc branch (arm = 0) -> VRC 0x80.  GATE 2: GATE 1 + relinquish at entry.
template <int GATE>
__device__ __forceinline__ void gate_prologue(int arm) {
    if constexpr (GATE >= 1) {
        __shared__ uint32_t tmem_base;
        const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
        if constexpr (GATE == 2) tmem_relinquish_1cta();
        if (arm) {   // never taken at runtime
            tmem_alloc_1cta<32>(slot);
            const uint32_t a = read_tmem_base(&tmem_base);
            if constexpr (GATE == 1) tmem_relinquish_1cta();
            tmem_dealloc_1cta<32>(a);
        }
    }
}
// toy shape (as in the hero): one float per thread, CTA of 32 threads
template <int GATE>
__global__ void __launch_bounds__(32) vadd_toy(const float* a, const float* b, float* c, long n, int arm) {
    gate_prologue<GATE>(arm);
    const long i = (long)blockIdx.x * 32 + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
// realistic shape: float4, grid-stride, any block size
template <int GATE>
__global__ void __launch_bounds__(1024) vadd_gs(const float4* a, const float4* b, float4* c, long n4, int arm) {
    gate_prologue<GATE>(arm);
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long)gridDim.x * blockDim.x) {
        const float4 x = a[i], y = b[i];
        c[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    }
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

// ------------------------------------------------------------------ stage cliff
static void stage_cliff() {
    const int nsm = num_sms();
    struct V { const char* name; void (*fn)(Rec*, unsigned long long, int); };
    const V vars[] = { {"NO_TCGEN05", k_plain_spin}, {"DORMANT_RELINQUISH", k_dormant_rel_spin}, {"EARLY_32", k_early32_spin} };
    const int bps_list[] = {12, 14, 16, 20, 24, 28, 32};
    const int w_list[] = {5, 20, 50};
    const int reps = 3;
    Rec* d = nullptr; CUDA_CHECK(cudaMalloc(&d, 32 * nsm * sizeof(Rec)));
    std::vector<Rec> h(32 * nsm);
    for (auto& v : vars) { v.fn<<<nsm, 32>>>(d, 1000ull, 0); }      // warmup
    CUDA_CHECK(cudaDeviceSynchronize());
    FILE* fs_ = openf("cliff_summary.csv");
    fprintf(fs_, "variant,bps,work_us,rep,span_us,max_ctas_per_sm,min_ctas_per_sm,die0_mean_ctas,die1_mean_ctas,"
                 "max_live_per_sm,max_alloc_wait_us\n");
    FILE* fc = openf("cliff_ctas.csv");
    fprintf(fc, "variant,bps,work_us,block,smid,die,t_pre_ns,t_alloc_ns,t_rel_ns,t_exit_ns\n");
    for (auto& v : vars) for (int bps : bps_list) for (int w : w_list) for (int rep = 0; rep < reps; ++rep) {
        const int grid = bps * nsm;
        CUDA_CHECK(cudaMemset(d, 0, grid * sizeof(Rec)));
        v.fn<<<grid, 32>>>(d, 1000ull * w, 0);
        CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h.data(), d, grid * sizeof(Rec), cudaMemcpyDeviceToHost));
        unsigned long long t0 = ~0ull, tend = 0; long long maxwait = 0;
        std::map<uint32_t, std::vector<std::pair<unsigned long long, int>>> ev;
        std::map<uint32_t, int> cnt;
        for (int b = 0; b < grid; ++b) {
            const Rec& r = h[b];
            t0 = std::min(t0, r.t_pre); tend = std::max(tend, r.t_exit); cnt[r.smid]++;
            ev[r.smid].push_back({r.t_pre, 1}); ev[r.smid].push_back({r.t_exit, -1});
            if (r.t_alloc) maxwait = std::max(maxwait, (long long)(r.t_alloc - r.t_pre));
        }
        int maxlive = 0;
        for (auto& [sm, e] : ev) {
            std::sort(e.begin(), e.end(), [](auto& x, auto& y) { return x.first != y.first ? x.first < y.first : x.second < y.second; });
            int c = 0; for (auto& [t, dd] : e) { c += dd; maxlive = std::max(maxlive, c); }
        }
        int mx = 0, mn = INT_MAX; double s0 = 0, s1 = 0; int k0 = 0, k1 = 0;
        for (auto& [sm, c] : cnt) {
            mx = std::max(mx, c); mn = std::min(mn, c);
            auto it = g_die.find(sm); int die = it == g_die.end() ? -1 : it->second;
            if (die == 0) { s0 += c; ++k0; } else if (die == 1) { s1 += c; ++k1; }
        }
        fprintf(fs_, "%s,%d,%d,%d,%.3f,%d,%d,%.2f,%.2f,%d,%.3f\n", v.name, bps, w, rep,
                double((long long)(tend - t0)) / 1e3, mx, mn, k0 ? s0 / k0 : -1.0, k1 ? s1 / k1 : -1.0, maxlive,
                double(maxwait) / 1e3);
        if (rep == 0) {
            for (int b = 0; b < grid; ++b) {
                const Rec& r = h[b];
                auto it = g_die.find(r.smid); int die = it == g_die.end() ? -1 : it->second;
                fprintf(fc, "%s,%d,%d,%d,%u,%d,%lld,%lld,%lld,%lld\n", v.name, bps, w, b, r.smid, die,
                        (long long)(r.t_pre - t0), r.t_alloc ? (long long)(r.t_alloc - t0) : -1LL,
                        r.t_rel ? (long long)(r.t_rel - t0) : -1LL, (long long)(r.t_exit - t0));
            }
        }
        if (rep == 0 && w == 50)
            printf("[CLIFF] %-19s bps=%2d W=%2d span=%8.1f us  ctas/SM max=%2d min=%2d  die0=%.2f die1=%.2f  live=%2d\n",
                   v.name, bps, w, double((long long)(tend - t0)) / 1e3, mx, mn, k0 ? s0 / k0 : -1.0, k1 ? s1 / k1 : -1.0, maxlive);
    }
    fclose(fs_); fclose(fc); cudaFree(d);
}

// ------------------------------------------------------------------ stage vecadd
template <typename K, typename... A>
static double time_ms(K kern, dim3 g, dim3 b, int iters, A... args) {
    for (int i = 0; i < 3; ++i) kern<<<g, b>>>(args...);
    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) kern<<<g, b>>>(args...);
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / iters;
}

static void stage_vecadd() {
    const int nsm = num_sms();
    const long nmax = 1l << 28;
    float *a, *b, *c;
    CUDA_CHECK(cudaMalloc(&a, nmax * 4)); CUDA_CHECK(cudaMalloc(&b, nmax * 4)); CUDA_CHECK(cudaMalloc(&c, nmax * 4));
    {   // a[i] = i % 1024, b[i] = 1 via a host pattern copied once
        std::vector<float> ha(1 << 20), hb(1 << 20, 1.0f);
        for (int i = 0; i < (1 << 20); ++i) ha[i] = float(i % 1024);
        for (long o = 0; o < nmax; o += (1 << 20)) {
            CUDA_CHECK(cudaMemcpy(a + o, ha.data(), (1 << 20) * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(b + o, hb.data(), (1 << 20) * 4, cudaMemcpyHostToDevice));
        }
    }
    FILE* f = openf("vecadd_shapes.csv");
    fprintf(f, "shape,threads,grid,log2n,gate,vrc_expected,occ_api,ms,gbps,bad\n");
    auto check = [&](long n) {
        std::vector<float> hc(4096);
        int bad = 0;
        for (long off : {0l, n / 2, n - 4096}) {
            CUDA_CHECK(cudaMemcpy(hc.data(), c + off, 4096 * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < 4096; ++i) if (hc[i] != float((off + i) % 1024) + 1.0f) ++bad;
        }
        return bad;
    };
    auto emit = [&](const char* shape, int thr, long grid, int log2n, int gate, int occ, double ms, int bad) {
        const long n = 1l << log2n;
        const double gbps = 12.0 * n / (ms * 1e-3) / 1e9;
        fprintf(f, "%s,%d,%ld,%d,%d,%s,%d,%.5f,%.1f,%d\n", shape, thr, grid, log2n, gate, gate ? "0x80" : "0x00", occ, ms, gbps, bad);
        printf("[VECADD] %-14s thr=%4d grid=%8ld n=2^%d gate=%d occ=%2d  %9.4f ms  %7.1f GB/s  bad=%d\n",
               shape, thr, grid, log2n, gate, occ, ms, gbps, bad);
        fflush(stdout);
    };
    const int arm = 0;
    // toy shape (32 threads, 1 element per thread), n = 2^24
    {
        const int log2n = 24; const long n = 1l << log2n; const long grid = n / 32;
        void* ks[] = { (void*)vadd_toy<0>, (void*)vadd_toy<1>, (void*)vadd_toy<2> };
        for (int g = 0; g < 3; ++g) {
            int occ = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, ks[g], 32, 0));
            CUDA_CHECK(cudaMemset(c, 0, n * 4));
            double ms = g == 0 ? time_ms(vadd_toy<0>, dim3(grid), dim3(32), 10, (const float*)a, (const float*)b, c, n, arm)
                      : g == 1 ? time_ms(vadd_toy<1>, dim3(grid), dim3(32), 5, (const float*)a, (const float*)b, c, n, arm)
                               : time_ms(vadd_toy<2>, dim3(grid), dim3(32), 10, (const float*)a, (const float*)b, c, n, arm);
            emit("toy_32thr", 32, grid, log2n, g, occ, ms, check(n));
        }
    }
    // realistic shapes: float4 grid-stride
    struct S { const char* name; int thr; long grid_per_sm; };   // grid_per_sm = 0 -> one float4 per thread
    const S shapes[] = { {"gs_256x8", 256, 8}, {"gs_1024x2", 1024, 2}, {"gs_1024x1", 1024, 1}, {"flat_256", 256, 0} };
    for (int log2n : {26, 28}) {
        const long n = 1l << log2n, n4 = n / 4;
        for (auto& s : shapes) {
            const long grid = s.grid_per_sm ? s.grid_per_sm * nsm : (n4 + s.thr - 1) / s.thr;
            void* ks[] = { (void*)vadd_gs<0>, (void*)vadd_gs<1>, (void*)vadd_gs<2> };
            for (int g = 0; g < 3; ++g) {
                int occ = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, ks[g], s.thr, 0));
                CUDA_CHECK(cudaMemset(c, 0, n * 4));
                const float4 *A = (const float4*)a, *B = (const float4*)b; float4* C = (float4*)c;
                double ms = g == 0 ? time_ms(vadd_gs<0>, dim3(grid), dim3(s.thr), 20, A, B, C, n4, arm)
                          : g == 1 ? time_ms(vadd_gs<1>, dim3(grid), dim3(s.thr), 20, A, B, C, n4, arm)
                                   : time_ms(vadd_gs<2>, dim3(grid), dim3(s.thr), 20, A, B, C, n4, arm);
                emit(s.name, s.thr, grid, log2n, g, occ, ms, check(n));
            }
        }
    }
    fclose(f);
    cudaFree(a); cudaFree(b); cudaFree(c);
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    printf("# out dir: %s\n", out_dir().c_str());
    if (mode == "all" || mode == "die" || mode == "cliff") {
        // die map and cliff in the same child: the cliff joins its per-SM counts to this GPU's die map
        int rc = run_isolated("die_cliff", 90, [&] {
            bool ok = stage_die();
            printf("# die ok=%d\n", ok);
            if (mode != "die") stage_cliff();
        });
        printf("# die_cliff rc=%d\n", rc);
    }
    if (mode == "all" || mode == "vecadd") {
        int rc = run_isolated("vecadd", 120, [] { stage_vecadd(); });
        printf("# vecadd rc=%d\n", rc);
    }
    printf("# DONE\n");
    return 0;
}
