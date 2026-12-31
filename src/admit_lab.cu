// @name:  admit_lab
// @arch:  sm_100a
// @flags: -lcuda
//
// admit_lab.cu - does the permit-admission interval depend on CTA size?
//
// Why (blog §3, "What If the CTAs Did Some Work?"): in the first cliff_lab run (data/cliff_lab_20261213/first_run) the
// early-relinquish vec_add took 439 ns per CTA per SM with 32-thread CTAs (toy) but 688 ns with 256-thread CTAs
// (flat_256). Sleeping 32-thread CTAs on the same GPU admitted every ~467 ns. Totals cannot tell
//   (a) admission interval grows with CTA size (a 256-thread CTA takes ~688 ns to admit), from
//   (b) admissions and additions do not fully overlap (plain time + N x ~460 ns).
//
// Pre-registered predictions (written before this run):
//   (a) => EMPTY gate-2 per-SM entry-to-entry interval rises with threads/CTA, and VADD gate-2 interval at 256
//          threads ~= EMPTY gate-2 interval at 256 threads (~690 ns).
//   (b) => EMPTY gate-2 interval roughly flat (~440-470 ns) in threads/CTA, and VADD gate-2 interval at 256 threads
//          > EMPTY gate-2 at 256 threads.
//   Gate 3 (only warp 0 relinquishes, as CUTLASS does) vs gate 2 (every warp relinquishes) tells whether the permit
//   comes back with the first warp's relinquish or the last.
//
// Kernels (all: one record per warp from lane 0 = %globaltimer at entry t0, after the prologue t1, at the end t2):
//   EMPTY  : prologue only.                      grid = 512 CTAs/SM.
//   VADD   : prologue + one float4 add / thread.  n = 2^26 floats (as in the first cliff_lab run), grid = n/4/threads.
//   gate 0 = no tcgen05 (VRC 0x00)   gate 2 = dead alloc branch (VRC 0x80) + every warp relinquishes at entry
//   gate 3 = dead alloc branch + only warp 0 relinquishes
// Plus TIMED: the untraced cliff_lab vadd_gs kernel (flat grid), CUDA events, 3 warm-up + 20 launches, gates 0-3,
// n = 2^26 and 2^28, to tie the traced shapes back to that run's totals.
//
// Mode `gsctl` (added Dec 31, after the first admit_lab run, data/admit_20261231): single-run control for the final vec_add table.
//   gs_256x8 (grid = 8 x SMs, grid-stride) and flat_256 (one float4 per thread), n = 2^28, gates 0/1/2/3,
//   3 interleaved repetitions (CUDA events, 3 warm-up + 20 launches each).
//   Pre-registered prediction (written before this run): gs_256x8 gate 3 within ~1% of gate 2 (~507-510 us), because
//   8 admissions/SM x (688 - 470) ns < 2 us; flat_256 gate 3 ~854 us; flat early stays ~1.7x grid-stride early.
//
// No device spin loops anywhere; every stage runs in a forked child with a wall-clock timeout.
// Build: nvcc -std=c++17 -O3 -gencode arch=compute_100a,code=sm_100a src/admit_lab.cu -lcuda -o build/admit_lab
// Run:   build/admit_lab [all|gsctl]   (default all; outputs to $OUT_DIR, else cwd)

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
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

// ------------------------------------------------------------------ device helpers (as in cliff_lab.cu)
__device__ __forceinline__ unsigned long long now() {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
}
__device__ __forceinline__ uint32_t get_smid() { uint32_t s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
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

// GATE 0: no tcgen05.  GATE 1: dead alloc branch (arm = 0) -> VRC 0x80, permit back on exit.
// GATE 2: GATE 1 + every warp relinquishes at entry (cliff_lab).  GATE 3: GATE 1 + only warp 0 relinquishes.
template <int GATE>
__device__ __forceinline__ void gate_prologue(int arm) {
    if constexpr (GATE >= 1) {
        __shared__ uint32_t tmem_base;
        const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
        if constexpr (GATE == 2) tmem_relinquish_1cta();
        if constexpr (GATE == 3) { if (threadIdx.x < 32) tmem_relinquish_1cta(); }
        if (arm) {   // never taken at runtime
            tmem_alloc_1cta<32>(slot);
            const uint32_t a = read_tmem_base(&tmem_base);
            if constexpr (GATE == 1) tmem_relinquish_1cta();
            tmem_dealloc_1cta<32>(a);
        }
    }
}

struct WRec { unsigned long long t0, t1, t2; };

template <int GATE, bool WORK>
__global__ void __launch_bounds__(1024)
k_trace(const float4* a, const float4* b, float4* c, long n4, int arm, WRec* rec, uint32_t* sm) {
    const unsigned long long t0 = now();
    gate_prologue<GATE>(arm);
    const unsigned long long t1 = now();
    if constexpr (WORK) {
        const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n4) {
            const float4 x = a[i], y = b[i];
            c[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
        }
    }
    const unsigned long long t2 = now();
    if ((threadIdx.x & 31) == 0) {
        const int nw = blockDim.x >> 5, w = threadIdx.x >> 5;
        rec[(long)blockIdx.x * nw + w] = {t0, t1, t2};
        if (w == 0) sm[blockIdx.x] = get_smid();
    }
}

// untraced, identical to cliff_lab.cu vadd_gs (flat grid => one float4 per thread)
template <int GATE>
__global__ void __launch_bounds__(1024) vadd_gs(const float4* a, const float4* b, float4* c, long n4, int arm) {
    gate_prologue<GATE>(arm);
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long)gridDim.x * blockDim.x) {
        const float4 x = a[i], y = b[i];
        c[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    }
}

// ------------------------------------------------------------------ host helpers (as in sdepth_lab.cu)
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

static double median(std::vector<double> v) {
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

// ------------------------------------------------------------------ inputs
static float *g_a, *g_b, *g_c;
static const long kNmax = 1l << 28;
static void init_inputs() {
    CUDA_CHECK(cudaMalloc(&g_a, kNmax * 4)); CUDA_CHECK(cudaMalloc(&g_b, kNmax * 4)); CUDA_CHECK(cudaMalloc(&g_c, kNmax * 4));
    std::vector<float> ha(1 << 20), hb(1 << 20, 1.0f);
    for (int i = 0; i < (1 << 20); ++i) ha[i] = float(i % 1024);
    for (long o = 0; o < kNmax; o += (1 << 20)) {
        CUDA_CHECK(cudaMemcpy(g_a + o, ha.data(), (1 << 20) * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(g_b + o, hb.data(), (1 << 20) * 4, cudaMemcpyHostToDevice));
    }
}
static int check_output(long n) {
    std::vector<float> hc(4096);
    int bad = 0;
    for (long off : {0l, n / 2, n - 4096}) {
        CUDA_CHECK(cudaMemcpy(hc.data(), g_c + off, 4096 * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 4096; ++i) if (hc[i] != float((off + i) % 1024) + 1.0f) ++bad;
    }
    return bad;
}

// ------------------------------------------------------------------ stage trace
using TraceFn = void (*)(const float4*, const float4*, float4*, long, int, WRec*, uint32_t*);
static TraceFn trace_fn(bool work, int gate) {
    if (work) return gate == 0 ? k_trace<0, true> : gate == 2 ? k_trace<2, true> : k_trace<3, true>;
    return gate == 0 ? k_trace<0, false> : gate == 2 ? k_trace<2, false> : k_trace<3, false>;
}

static void stage_trace() {
    const int nsm = num_sms();
    const int thr_list[] = {32, 64, 128, 256, 512, 1024};
    const int gates[] = {0, 2, 3};
    const int reps = 3;
    const long n_vadd = 1l << 26, n4 = n_vadd / 4;
    const long max_warps = std::max(512l * nsm * 32, n4 / 32);   // EMPTY at 1024 thr vs VADD at 32 thr
    const long max_ctas = std::max(512l * nsm, n4 / 32);
    WRec* d_rec; uint32_t* d_sm;
    CUDA_CHECK(cudaMalloc(&d_rec, max_warps * sizeof(WRec))); CUDA_CHECK(cudaMalloc(&d_sm, max_ctas * 4));
    std::vector<WRec> rec(max_warps); std::vector<uint32_t> smv(max_ctas);

    FILE* fs_ = openf("admit_summary.csv");
    fprintf(fs_, "kernel,threads,gate,occ_api,grid,ctas_per_sm,rep,bad,span_us,ns_per_cta_per_sm,"
                 "interval_med_of_sm_med_ns,interval_eff_ns,interval_sm_med_min_ns,interval_sm_med_max_ns,"
                 "warp_spread_med_ns,entry_to_rel_med_ns,rel_to_next_entry_med_ns,lifetime_med_ns,mean_live_per_sm\n");
    FILE* fm = openf("admit_per_sm.csv");
    fprintf(fm, "kernel,threads,gate,rep,smid,ctas,interval_med_ns,rel_to_next_entry_med_ns\n");
    FILE* fr = openf("admit_raw_sm0_sm1.csv");
    fprintf(fr, "kernel,threads,gate,rep,block,smid,warp,t0_ns,t1_ns,t2_ns\n");

    for (int work = 0; work <= 1; ++work) for (int thr : thr_list) for (int gate : gates) {
        if (gate == 3 && thr == 32) continue;                 // identical to gate 2 with one warp
        const char* kname = work ? "VADD" : "EMPTY";
        const long grid = work ? n4 / thr : 512l * nsm;
        const int nw = thr / 32;
        TraceFn fn = trace_fn(work, gate);
        int occ = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, thr, 0));
        // warm-up
        fn<<<grid, thr>>>((const float4*)g_a, (const float4*)g_b, (float4*)g_c, n4, 0, d_rec, d_sm);
        CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        for (int rep = 0; rep < reps; ++rep) {
            if (work) CUDA_CHECK(cudaMemset(g_c, 0, n_vadd * 4));
            CUDA_CHECK(cudaMemset(d_rec, 0, grid * nw * sizeof(WRec)));
            fn<<<grid, thr>>>((const float4*)g_a, (const float4*)g_b, (float4*)g_c, n4, 0, d_rec, d_sm);
            CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
            const int bad = work ? check_output(n_vadd) : 0;
            CUDA_CHECK(cudaMemcpy(rec.data(), d_rec, grid * nw * sizeof(WRec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(smv.data(), d_sm, grid * 4, cudaMemcpyDeviceToHost));

            struct Cta { unsigned long long entry, last_entry, rel, end; };
            std::map<uint32_t, std::vector<Cta>> per;
            unsigned long long tmin = ~0ull, tmax = 0;
            std::vector<double> spread, e2r, life;
            for (long bk = 0; bk < grid; ++bk) {
                Cta c{~0ull, 0, 0, 0};
                for (int w = 0; w < nw; ++w) {
                    const WRec& r = rec[bk * nw + w];
                    c.entry = std::min(c.entry, r.t0); c.last_entry = std::max(c.last_entry, r.t0);
                    c.end = std::max(c.end, r.t2);
                    if (gate == 3 ? w == 0 : true) c.rel = std::max(c.rel, r.t1);
                }
                tmin = std::min(tmin, c.entry); tmax = std::max(tmax, c.end);
                spread.push_back(double(c.last_entry - c.entry));
                e2r.push_back(double(c.rel - c.entry));
                life.push_back(double(c.end - c.entry));
                per[smv[bk]].push_back(c);
            }
            const double span = double(tmax - tmin);
            std::vector<double> sm_med, all_r2n; double inv = 0, live = 0;
            for (auto& [s, v] : per) {
                std::sort(v.begin(), v.end(), [](const Cta& x, const Cta& y) { return x.entry < y.entry; });
                std::vector<double> iv, r2n;
                for (size_t k = 1; k < v.size(); ++k) {
                    iv.push_back(double(v[k].entry - v[k - 1].entry));
                    r2n.push_back(double((long long)v[k].entry - (long long)v[k - 1].rel));
                }
                for (auto& c : v) live += double(c.end - c.entry);
                const double m = median(iv), m2 = median(r2n);
                sm_med.push_back(m); if (m > 0) inv += 1.0 / m;
                all_r2n.insert(all_r2n.end(), r2n.begin(), r2n.end());
                fprintf(fm, "%s,%d,%d,%d,%u,%zu,%.0f,%.0f\n", kname, thr, gate, rep, s, v.size(), m, m2);
            }
            const double l_eff = per.size() / inv;
            const double ns_per = span / (double(grid) / nsm);
            const double mlive = live / (span * nsm);
            fprintf(fs_, "%s,%d,%d,%d,%ld,%.1f,%d,%d,%.2f,%.1f,%.0f,%.1f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.2f\n",
                    kname, thr, gate, occ, grid, double(grid) / nsm, rep, bad, span / 1e3, ns_per, median(sm_med), l_eff,
                    *std::min_element(sm_med.begin(), sm_med.end()), *std::max_element(sm_med.begin(), sm_med.end()),
                    median(spread), median(e2r), median(all_r2n), median(life), mlive);
            printf("[TRACE] %-5s thr=%4d gate=%d occ=%2d grid=%7ld rep=%d bad=%d span=%8.1f us  %5.0f ns/CTA/SM  "
                   "interval med %4.0f eff %5.1f [%4.0f..%4.0f]  spread %4.0f  e2rel %4.0f  rel->next %4.0f  life %5.0f  live %.2f\n",
                   kname, thr, gate, occ, grid, rep, bad, span / 1e3, ns_per, median(sm_med), l_eff,
                   *std::min_element(sm_med.begin(), sm_med.end()), *std::max_element(sm_med.begin(), sm_med.end()),
                   median(spread), median(e2r), median(all_r2n), median(life), mlive);
            fflush(stdout);
            if (rep == 0) {
                for (long bk = 0; bk < grid; ++bk) {
                    if (smv[bk] > 1) continue;
                    for (int w = 0; w < nw; ++w) {
                        const WRec& r = rec[bk * nw + w];
                        fprintf(fr, "%s,%d,%d,%d,%ld,%u,%d,%lld,%lld,%lld\n", kname, thr, gate, rep, bk, smv[bk], w,
                                (long long)(r.t0 - tmin), (long long)(r.t1 - tmin), (long long)(r.t2 - tmin));
                    }
                }
            }
        }
    }
    fclose(fs_); fclose(fm); fclose(fr);
    cudaFree(d_rec); cudaFree(d_sm);
}

// ------------------------------------------------------------------ stage timed (untraced, as cliff_lab)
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
static void stage_timed() {
    const int nsm = num_sms();
    FILE* f = openf("admit_timed.csv");
    fprintf(f, "threads,grid,ctas_per_sm,log2n,gate,occ_api,ms,gbps,ns_per_cta_per_sm,bad\n");
    const int thr_list[] = {32, 64, 128, 256, 512, 1024};
    using K = void (*)(const float4*, const float4*, float4*, long, int);
    const K ks[] = {vadd_gs<0>, vadd_gs<1>, vadd_gs<2>, vadd_gs<3>};
    for (int log2n : {26, 28}) for (int thr : thr_list) for (int g = 0; g < 4; ++g) {
        if (g == 3 && thr == 32) continue;
        const long n = 1l << log2n, n4 = n / 4, grid = n4 / thr;
        if (g == 1 && log2n == 28 && thr < 128) continue;     // dormant at 2M CTAs: slow and not needed
        int occ = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, ks[g], thr, 0));
        CUDA_CHECK(cudaMemset(g_c, 0, n * 4));
        const double ms = time_ms(ks[g], dim3(grid), dim3(thr), 20, (const float4*)g_a, (const float4*)g_b, (float4*)g_c, n4, 0);
        const int bad = check_output(n);
        const double gbps = 12.0 * n / (ms * 1e-3) / 1e9;
        const double per = ms * 1e6 / (double(grid) / nsm);
        fprintf(f, "%d,%ld,%.1f,%d,%d,%d,%.5f,%.1f,%.1f,%d\n", thr, grid, double(grid) / nsm, log2n, g, occ, ms, gbps, per, bad);
        printf("[TIMED] thr=%4d grid=%8ld n=2^%d gate=%d occ=%2d %9.4f ms %7.1f GB/s %6.1f ns/CTA/SM bad=%d\n",
               thr, grid, log2n, g, occ, ms, gbps, per, bad);
        fflush(stdout);
    }
    fclose(f);
}

static void stage_gsctl() {
    const int nsm = num_sms();
    FILE* f = openf("admit_gsctl.csv");
    fprintf(f, "rep,shape,threads,grid,log2n,gate,occ_api,ms,gbps,bad\n");
    using K = void (*)(const float4*, const float4*, float4*, long, int);
    const K ks[] = {vadd_gs<0>, vadd_gs<1>, vadd_gs<2>, vadd_gs<3>};
    const int log2n = 28; const long n = 1l << log2n, n4 = n / 4;
    struct S { const char* name; long grid; };
    const S shapes[] = { {"gs_256x8", 8l * nsm}, {"flat_256", n4 / 256} };
    for (int rep = 0; rep < 3; ++rep) for (auto& sh : shapes) for (int g = 0; g < 4; ++g) {
        int occ = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, ks[g], 256, 0));
        CUDA_CHECK(cudaMemset(g_c, 0, n * 4));
        const double ms = time_ms(ks[g], dim3(sh.grid), dim3(256), 20, (const float4*)g_a, (const float4*)g_b, (float4*)g_c, n4, 0);
        const int bad = check_output(n);
        const double gbps = 12.0 * n / (ms * 1e-3) / 1e9;
        fprintf(f, "%d,%s,256,%ld,%d,%d,%d,%.5f,%.1f,%d\n", rep, sh.name, sh.grid, log2n, g, occ, ms, gbps, bad);
        printf("[GSCTL] rep=%d %-9s grid=%7ld gate=%d occ=%d %9.4f ms %7.1f GB/s bad=%d\n", rep, sh.name, sh.grid, g, occ, ms, gbps, bad);
        fflush(stdout);
    }
    fclose(f);
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    printf("# out dir: %s  mode=%s\n", out_dir().c_str(), mode.c_str());
    if (mode == "gsctl") {
        int rc = run_isolated("gsctl", 120, [] {
            cudaDeviceProp p{}; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
            printf("# %s, %d SMs\n", p.name, p.multiProcessorCount);
            init_inputs();
            stage_gsctl();
        });
        printf("# gsctl rc=%d\n# DONE\n", rc);
        return 0;
    }
    int rc = run_isolated("admit", 240, [] {
        cudaDeviceProp p{}; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
        int drv = 0; CUDA_CHECK(cudaDriverGetVersion(&drv));
        printf("# %s, %d SMs, driver API %d\n", p.name, p.multiProcessorCount, drv);
        init_inputs();
        stage_trace();
        stage_timed();
    });
    printf("# admit rc=%d\n# DONE\n", rc);
    return 0;
}
