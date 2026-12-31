// @name:  timing_audit
// @arch:  sm_100a
// @flags: -lcuda
//
// timing_audit.cu - independent audit of %globaltimer-based timing used by the
// tcgen05 admission-gate study (b200_verify / tcgen05_probe / part2_lab).
//
//   T1 epoch : raw %globaltimer magnitude vs host CLOCK_REALTIME; double ulp there.
//   T2 tick  : 4096 back-to-back reads per CTA on every SM (1 CTA/SM): delta histogram,
//              backwards steps, residues mod 32, reads per distinct value, 64-bit vs lo/hi.
//   T3 skew  : NTP-style ping-pong (cooperative launch, 1 CTA/SM) between an anchor SM and
//              every other SM; per-SM offset = t2 - (t1+t4)/2 at min-RTT round, hard bound
//              [t2-t4, t2-t1]. All spins bail out on a globaltimer AND an iteration cap.
//   T4 HOL   : replay of b200_verify run_hol_impl (same kernels/grids/holds/priorities);
//              raw absolute per-CTA records -> hol_raw.csv; gap recomputed with old double
//              arithmetic, integer arithmetic, and skew-corrected integer arithmetic.
//
// Build: nvcc -std=c++17 -O3 -gencode arch=compute_100a,code=sm_100a timing_audit.cu -lcuda -o timing_audit
// Each stage runs in a forked child with a hard wall-clock timeout.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <map>
#include <set>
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
__device__ __forceinline__ unsigned long long gt() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}
__device__ __forceinline__ unsigned long long clk() {
    unsigned long long c;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory");
    return c;
}
__device__ __forceinline__ uint32_t gt_lo() { uint32_t v; asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(v) :: "memory"); return v; }
__device__ __forceinline__ uint32_t gt_hi() { uint32_t v; asm volatile("mov.u32 %0, %%globaltimer_hi;" : "=r"(v) :: "memory"); return v; }
__device__ __forceinline__ uint32_t get_smid() { uint32_t s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__device__ __forceinline__ uint32_t ld_acq(const uint32_t* p) {
    uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_rel(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// ------------------------------------------------------------------ T1/T2 kernels
constexpr int kReads = 4096;
struct TickHdr { unsigned long long c0, c1, g64, lohi; uint32_t smid, lo, hi, pad; };

__global__ void k_epoch(unsigned long long* o) { o[0] = gt(); }

__global__ void k_tick(unsigned long long* reads, TickHdr* hdr) {
    extern __shared__ uint8_t big[];
    if (threadIdx.x != 0) return;
    unsigned long long* r = reads + size_t(blockIdx.x) * kReads;
    unsigned long long buf[64];
    const unsigned long long c0 = clk();
    for (int i = 0; i < kReads; i += 64) {
        #pragma unroll
        for (int j = 0; j < 64; ++j) buf[j] = gt();
        #pragma unroll
        for (int j = 0; j < 64; ++j) r[i + j] = buf[j];
    }
    const unsigned long long c1 = clk();
    // 64-bit read bracketed by separate hi/lo reads (tearing / consistency check)
    uint32_t hi0 = gt_hi(); uint32_t lo = gt_lo(); unsigned long long g = gt(); uint32_t hi1 = gt_hi();
    TickHdr h; h.c0 = c0; h.c1 = c1; h.g64 = g; h.lohi = (unsigned long long)hi0 << 32 | lo;
    h.smid = get_smid(); h.lo = lo; h.hi = hi1; h.pad = (hi0 != hi1);
    hdr[blockIdx.x] = h;
    big[0] = 0;  // keep dynamic smem referenced
}

// ------------------------------------------------------------------ T3 ping-pong
constexpr int kRounds = 16;
constexpr int kStride = 32;  // u32 per flag -> 128 B apart
struct PingRec { unsigned long long t1[kRounds], t2[kRounds], t4[kRounds]; uint32_t smid, ok; };

__global__ void k_ping(uint32_t* ping, uint32_t* pong, int* slot_of_block, PingRec* rec,
                       uint32_t anchor_smid, int* err, unsigned long long budget_ns) {
    extern __shared__ uint8_t big[];
    if (threadIdx.x != 0) return;
    big[0] = 0;
    const uint32_t sm = get_smid();
    const int G = gridDim.x;
    const unsigned long long deadline = gt() + budget_ns;
    const long long kMaxIt = 1ll << 26;
    if (sm == anchor_smid) {
        for (int p = 0; p < G; ++p) {
            if (p == (int)blockIdx.x) continue;
            for (int r = 0; r < kRounds; ++r) {
                const unsigned long long t1 = gt();
                st_rel(&ping[p * kStride], r + 1);
                long long it = 0; bool ok = true;
                while (ld_acq(&pong[p * kStride]) != (uint32_t)(r + 1)) {
                    if ((++it & 255) == 0 && (gt() > deadline || it > kMaxIt)) { ok = false; break; }
                }
                const unsigned long long t4 = gt();
                if (!ok) { atomicAdd(err, 1); return; }
                rec[p].t1[r] = t1; rec[p].t4[r] = t4;
            }
        }
        rec[blockIdx.x].smid = sm; rec[blockIdx.x].ok = 2;  // 2 = anchor
    } else {
        const int p = blockIdx.x;
        rec[p].smid = sm;
        for (int r = 0; r < kRounds; ++r) {
            long long it = 0; bool ok = true;
            while (ld_acq(&ping[p * kStride]) != (uint32_t)(r + 1)) {
                if ((++it & 255) == 0 && (gt() > deadline || it > kMaxIt)) { ok = false; break; }
            }
            const unsigned long long t2 = gt();
            if (!ok) { atomicAdd(err, 1); return; }
            st_rel(&pong[p * kStride], r + 1);
            rec[p].t2[r] = t2;
        }
        rec[p].ok = 1;
    }
    (void)slot_of_block;
}

// ------------------------------------------------------------------ T4 HOL kernels (copied from b200_verify.cu)
struct Rec { unsigned long long t_pre, t_alloc, t_del, t_rel, t_exit; uint32_t smid, addr; };
constexpr uint32_t kNoAddr = 0xFFFFFFFFu;
__device__ __forceinline__ unsigned long long now() {  // identical to b200_verify (no memory clobber)
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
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
constexpr int kBigSmemWords = 40 * 1024 / 4;
__global__ void __launch_bounds__(32) k_smem_plain(Rec* out, unsigned long long hold, int) {
    __shared__ uint32_t bigs[kBigSmemWords];
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    volatile uint32_t* vb = bigs; vb[threadIdx.x * (kBigSmemWords / 32)] = threadIdx.x;
    spin_ns(hold); r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}
__global__ void __launch_bounds__(32) k_plain_spin(Rec* out, unsigned long long hold, int) {
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    spin_ns(hold); r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}
__global__ void __launch_bounds__(32) k_tmem_late(Rec* out, unsigned long long hold, int) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    tmem_alloc_1cta<32>(slot);
    r.addr = read_tmem_base(&tmem_base); r.t_alloc = now();
    spin_ns(hold);
    tmem_relinquish_1cta(); r.t_rel = now();
    tmem_dealloc_1cta<32>(r.addr); r.t_del = now();
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}
using KernelFn = void (*)(Rec*, unsigned long long, int);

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
static unsigned long long host_rt_ns() {
    timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    return (unsigned long long)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
static double old_gap(unsigned long long a, unsigned long long b) { return (double(a) - double(b)) / 1e3; }  // a - b, old style
static double int_gap(unsigned long long a, unsigned long long b) { return double((long long)(a - b)) / 1e3; }

// ------------------------------------------------------------------ T1 + T2
static void stage_tick() {
    int nsm = 0; CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    unsigned long long* d_e; CUDA_CHECK(cudaMalloc(&d_e, 8));
    k_epoch<<<1, 1>>>(d_e); CUDA_CHECK(cudaDeviceSynchronize());  // warm
    unsigned long long h0 = host_rt_ns();
    k_epoch<<<1, 1>>>(d_e); CUDA_CHECK(cudaDeviceSynchronize());
    unsigned long long h1 = host_rt_ns(), g = 0;
    CUDA_CHECK(cudaMemcpy(&g, d_e, 8, cudaMemcpyDeviceToHost));
    const double ulp = std::nextafter(double(g), INFINITY) - double(g);
    printf("[T1] globaltimer=%llu (log2=%.3f) host_realtime=[%llu..%llu] gt-host_mid=%+.3f ms  double ulp at gt=%.0f ns\n",
           g, std::log2(double(g)), h0, h1, (double((long long)(g - (h0 + (h1 - h0) / 2)))) / 1e6, ulp);

    const int dyn = 120 * 1024;  // force 1 CTA/SM
    CUDA_CHECK(cudaFuncSetAttribute(k_tick, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
    unsigned long long* d_r; TickHdr* d_h;
    CUDA_CHECK(cudaMalloc(&d_r, size_t(nsm) * kReads * 8));
    CUDA_CHECK(cudaMalloc(&d_h, nsm * sizeof(TickHdr)));
    k_tick<<<nsm, 32, dyn>>>(d_r, d_h); CUDA_CHECK(cudaDeviceSynchronize());  // warm
    k_tick<<<nsm, 32, dyn>>>(d_r, d_h); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<unsigned long long> r(size_t(nsm) * kReads); std::vector<TickHdr> h(nsm);
    CUDA_CHECK(cudaMemcpy(r.data(), d_r, r.size() * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h.data(), d_h, nsm * sizeof(TickHdr), cudaMemcpyDeviceToHost));

    std::map<long long, long long> dh;  // delta histogram (all SMs)
    std::map<unsigned, long long> res32;
    long long back = 0, distinct = 0, n = 0, tear = 0, lohi_bad = 0;
    double max_dbl_err = 0, sum_abs = 0; long long nerr = 0, nerr_nonzero = 0;
    std::vector<double> ns_per_read;
    FILE* f = openf("tick_raw_sm0.csv");
    fprintf(f, "cta,smid,i,gt\n");
    for (int b = 0; b < nsm; ++b) {
        const unsigned long long* x = &r[size_t(b) * kReads];
        for (int i = 0; i < kReads; ++i) {
            res32[x[i] % 32]++;
            if (b < 2) fprintf(f, "%d,%u,%d,%llu\n", b, h[b].smid, i, x[i]);
            if (i) {
                long long d = (long long)(x[i] - x[i - 1]);
                dh[d]++; ++n; if (d < 0) ++back; if (d) ++distinct;
            }
        }
        // double vs integer subtraction for all pairs (i, i+k), k in {1,7,63,511,4095}
        for (int k : {1, 7, 63, 511, 4095})
            for (int i = 0; i + k < kReads; ++i) {
                double e = std::fabs(old_gap(x[i + k], x[i]) - int_gap(x[i + k], x[i])) * 1e3;
                max_dbl_err = std::max(max_dbl_err, e); sum_abs += e; ++nerr; if (e > 0) ++nerr_nonzero;
            }
        ns_per_read.push_back(double(x[kReads - 1] - x[0]) / (kReads - 1));
        tear += h[b].pad;
        if ((h[b].g64 >> 32) != h[b].hi && (h[b].g64 >> 32) != (h[b].lohi >> 32)) ++lohi_bad;
    }
    fclose(f);
    printf("[T2] %d CTAs x %d reads: steps=%lld backwards=%lld changes=%lld (%.1f reads/change)\n",
           nsm, kReads, n, back, distinct, double(n) / std::max(1ll, distinct));
    printf("[T2] delta histogram (ns:count, top 12):");
    std::vector<std::pair<long long, long long>> v(dh.begin(), dh.end());
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second > b.second; });
    for (size_t i = 0; i < v.size() && i < 12; ++i) printf(" %lld:%lld", v[i].first, v[i].second);
    long long minpos = LLONG_MAX; for (auto& [d, c] : dh) if (d > 0) minpos = std::min(minpos, d);
    printf("\n[T2] min nonzero delta=%lld ns; residues mod 32 of absolute values:", minpos);
    for (auto& [k, c] : res32) printf(" %u:%lld", k, c);
    std::sort(ns_per_read.begin(), ns_per_read.end());
    printf("\n[T2] median gt-ns per read=%.2f; clk per read (CTA0)=%.2f; hi/lo tear-bracket changes=%lld lohi-inconsistent=%lld\n",
           ns_per_read[nsm / 2], double(h[0].c1 - h[0].c0) / kReads, tear, lohi_bad);
    printf("[T2] double-vs-int gap error over %lld real pairs: max=%.0f ns mean=%.1f ns nonzero=%.1f%%\n",
           nerr, max_dbl_err, sum_abs / nerr, 100.0 * nerr_nonzero / nerr);
    printf("[T2] CTA0 smid=%u first8:", h[0].smid);
    for (int i = 0; i < 8; ++i) printf(" %llu", r[i]);
    printf("\n");
}

// ------------------------------------------------------------------ T3
static std::map<uint32_t, double> g_off;  // smid -> offset (ns) relative to anchor (filled in same child)

static bool stage_skew_impl(uint32_t anchor, const char* tag, bool keep) {
    int nsm = 0; CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    const int dyn = 120 * 1024;
    CUDA_CHECK(cudaFuncSetAttribute(k_ping, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
    int per_sm = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_ping, 32, dyn));
    uint32_t *d_ping, *d_pong; int* d_err; PingRec* d_rec;
    CUDA_CHECK(cudaMalloc(&d_ping, nsm * kStride * 4)); CUDA_CHECK(cudaMalloc(&d_pong, nsm * kStride * 4));
    CUDA_CHECK(cudaMalloc(&d_err, 4)); CUDA_CHECK(cudaMalloc(&d_rec, nsm * sizeof(PingRec)));
    CUDA_CHECK(cudaMemset(d_ping, 0, nsm * kStride * 4)); CUDA_CHECK(cudaMemset(d_pong, 0, nsm * kStride * 4));
    CUDA_CHECK(cudaMemset(d_err, 0, 4)); CUDA_CHECK(cudaMemset(d_rec, 0, nsm * sizeof(PingRec)));
    int* dummy = nullptr; unsigned long long budget = 300'000'000ull;  // 300 ms in-kernel bailout
    void* args[] = { &d_ping, &d_pong, &dummy, &d_rec, &anchor, &d_err, &budget };
    cudaError_t lrc = cudaLaunchCooperativeKernel((void*)k_ping, nsm, 32, args, dyn, 0);
    if (lrc != cudaSuccess) { printf("[T3] coop launch failed: %s (per_sm=%d)\n", cudaGetErrorString(lrc), per_sm); return false; }
    CUDA_CHECK(cudaDeviceSynchronize());
    int err = 0; CUDA_CHECK(cudaMemcpy(&err, d_err, 4, cudaMemcpyDeviceToHost));
    std::vector<PingRec> rec(nsm); CUDA_CHECK(cudaMemcpy(rec.data(), d_rec, nsm * sizeof(PingRec), cudaMemcpyDeviceToHost));
    int anchor_seen = 0; for (auto& x : rec) anchor_seen += (x.ok == 2);
    printf("[T3-%s] anchor smid=%u seen=%d errors=%d per_sm_occ=%d\n", tag, anchor, anchor_seen, err, per_sm);
    if (err || anchor_seen != 1) return false;

    FILE* f = openf((std::string("skew_") + tag + ".csv").c_str());
    fprintf(f, "smid,round,t1,t2,t4,rtt_ns,offset_mid_ns\n");
    std::vector<double> rtts, offs, lo_b, hi_b; std::vector<std::pair<double, double>> rtt_off;
    for (int p = 0; p < nsm; ++p) {
        if (rec[p].ok != 1) continue;
        int best = 0; unsigned long long bestr = ~0ull;
        for (int k = 0; k < kRounds; ++k) {
            const auto& R = rec[p];
            unsigned long long rtt = R.t4[k] - R.t1[k];
            double off = double((long long)(R.t2[k] - R.t1[k])) - double(rtt) / 2;
            fprintf(f, "%u,%d,%llu,%llu,%llu,%llu,%.1f\n", R.smid, k, R.t1[k], R.t2[k], R.t4[k], rtt, off);
            if (k >= 2 && rtt < bestr) { bestr = rtt; best = k; }  // skip 2 warm rounds
        }
        const auto& R = rec[p];
        double off = double((long long)(R.t2[best] - R.t1[best])) - double(bestr) / 2;
        double lo = double((long long)(R.t2[best] - R.t4[best])), hi = double((long long)(R.t2[best] - R.t1[best]));
        rtts.push_back(double(bestr)); offs.push_back(off); lo_b.push_back(lo); hi_b.push_back(hi);
        rtt_off.push_back({double(bestr), off});
        if (keep) g_off[R.smid] = off;
    }
    fclose(f);
    if (keep) g_off[anchor] = 0.0;
    auto pct = [](std::vector<double> x, double q) { std::sort(x.begin(), x.end()); return x[size_t(q * (x.size() - 1))]; };
    printf("[T3-%s] peers=%zu  minRTT ns: p0=%.0f p50=%.0f p100=%.0f\n", tag, rtts.size(), pct(rtts, 0), pct(rtts, .5), pct(rtts, 1));
    printf("[T3-%s] midpoint offset ns: min=%.0f p10=%.0f p50=%.0f p90=%.0f max=%.0f\n", tag,
           pct(offs, 0), pct(offs, .1), pct(offs, .5), pct(offs, .9), pct(offs, 1));
    printf("[T3-%s] hard bounds: max(lower)=%.0f  min(upper)=%.0f  (offset of every SM lies in its own [t2-t4, t2-t1])\n",
           tag, pct(lo_b, 1), pct(hi_b, 0));
    // split by RTT cluster (near = same die as anchor, far = other die)
    double thr = (pct(rtts, 0) + pct(rtts, 1)) / 2;
    std::vector<double> near, far;
    for (auto& [rt, o] : rtt_off) (rt < thr ? near : far).push_back(o);
    if (!near.empty() && !far.empty())
        printf("[T3-%s] RTT split at %.0f ns: near n=%zu offset p50=%.0f [%.0f..%.0f]; far n=%zu offset p50=%.0f [%.0f..%.0f]\n",
               tag, thr, near.size(), pct(near, .5), pct(near, 0), pct(near, 1), far.size(), pct(far, .5), pct(far, 0), pct(far, 1));
    uint32_t far_sm = anchor; double far_rtt = 0;
    for (int p = 0; p < nsm; ++p) if (rec[p].ok == 1) {
        int best = 2; unsigned long long br = ~0ull;
        for (int k = 2; k < kRounds; ++k) if (rec[p].t4[k] - rec[p].t1[k] < br) { br = rec[p].t4[k] - rec[p].t1[k]; best = k; }
        if (double(br) > far_rtt) { far_rtt = double(br); far_sm = rec[p].smid; }
    }
    printf("[T3-%s] farthest peer smid=%u minRTT=%.0f ns\n", tag, far_sm, far_rtt);
    if (keep) { setenv("TA_FAR_SM", std::to_string(far_sm).c_str(), 1); }
    cudaFree(d_ping); cudaFree(d_pong); cudaFree(d_err); cudaFree(d_rec);
    return true;
}

// ------------------------------------------------------------------ T4
static void spin_host_us(double us) {
    using c = std::chrono::steady_clock;
    auto until = c::now() + std::chrono::duration_cast<c::duration>(std::chrono::duration<double, std::micro>(us));
    while (c::now() < until) {}
}

static void stage_hol() {
    int nsm = 0; CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    int occ_smem = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_smem, k_smem_plain, 32, 0));
    const int waves = 24, ga_late = waves * nsm, ga_smem = occ_smem * waves * nsm, gb = 8 * nsm;
    const unsigned long long hold_a = 200'000ull, hold_b = 10'000ull;
    Rec *d_a, *d_b;
    CUDA_CHECK(cudaMalloc(&d_a, std::max(ga_late, ga_smem) * sizeof(Rec)));
    CUDA_CHECK(cudaMalloc(&d_b, gb * sizeof(Rec)));
    std::vector<Rec> ha(std::max(ga_late, ga_smem)), hb(gb);
    int least = 0, greatest = 0; CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    cudaStream_t sa, slb, shb;
    CUDA_CHECK(cudaStreamCreateWithPriority(&sa, cudaStreamNonBlocking, least));
    CUDA_CHECK(cudaStreamCreateWithPriority(&slb, cudaStreamNonBlocking, least));
    CUDA_CHECK(cudaStreamCreateWithPriority(&shb, cudaStreamNonBlocking, greatest));
    k_tmem_late<<<nsm, 32>>>(d_a, 1000ull, 0); k_smem_plain<<<nsm, 32>>>(d_a, 1000ull, 0);
    k_plain_spin<<<nsm, 32>>>(d_b, 1000ull, 0); CUDA_CHECK(cudaDeviceSynchronize());

    struct HC { const char* name; KernelFn fn; int ga; bool hi; };
    const HC hcs[] = {
        {"LATE_24w_equal_prio", k_tmem_late, ga_late, false}, {"LATE_24w_high_prio", k_tmem_late, ga_late, true},
        {"SMEM_24w_equal_prio", k_smem_plain, ga_smem, false}, {"SMEM_24w_high_prio", k_smem_plain, ga_smem, true},
    };
    FILE* raw = openf("hol_raw.csv");
    fprintf(raw, "case,rep,kernel,block,smid,t_pre,t_alloc,t_rel,t_exit\n");
    FILE* sum = openf("hol_gap_compare.csv");
    fprintf(sum, "case,rep,a_last_disp_rel_us,b_first_rel_us,gap_old_double_us,gap_int_us,gap_rel_cols_us,gap_skewcorr_us,a_last_smid,b_first_smid,off_a_ns,off_b_ns,a_unset,b_unset\n");
    for (const HC& hc : hcs) {
        cudaStream_t sb = hc.hi ? shb : slb;
        for (int rep = 0; rep < 3; ++rep) {
            CUDA_CHECK(cudaMemsetAsync(d_a, 0, hc.ga * sizeof(Rec), sa));
            CUDA_CHECK(cudaMemsetAsync(d_b, 0, gb * sizeof(Rec), sb));
            CUDA_CHECK(cudaDeviceSynchronize());
            hc.fn<<<hc.ga, 32, 0, sa>>>(d_a, hold_a, 0);
            spin_host_us(20);
            k_plain_spin<<<gb, 32, 0, sb>>>(d_b, hold_b, 0);
            CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(ha.data(), d_a, hc.ga * sizeof(Rec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb.data(), d_b, gb * sizeof(Rec), cudaMemcpyDeviceToHost));
            unsigned long long t0 = ~0ull, ald = 0, bfs = ~0ull; uint32_t ald_sm = 0, bfs_sm = 0; int au = 0, bu = 0;
            for (int i = 0; i < hc.ga; ++i) {
                const Rec& r = ha[i]; if (!r.t_pre) { ++au; continue; }
                t0 = std::min(t0, r.t_pre); if (r.t_pre > ald) { ald = r.t_pre; ald_sm = r.smid; }
                fprintf(raw, "%s,%d,A,%d,%u,%llu,%llu,%llu,%llu\n", hc.name, rep, i, r.smid, r.t_pre, r.t_alloc, r.t_rel, r.t_exit);
            }
            for (int i = 0; i < gb; ++i) {
                const Rec& r = hb[i]; if (!r.t_pre) { ++bu; continue; }
                t0 = std::min(t0, r.t_pre); if (r.t_pre < bfs) { bfs = r.t_pre; bfs_sm = r.smid; }
                fprintf(raw, "%s,%d,B,%d,%u,%llu,%llu,%llu,%llu\n", hc.name, rep, i, r.smid, r.t_pre, r.t_alloc, r.t_rel, r.t_exit);
            }
            const double a_rel = (ald - t0) / 1e3, b_rel = (bfs - t0) / 1e3;
            const double g_old = old_gap(bfs, ald), g_int = int_gap(bfs, ald);
            double oa = g_off.count(ald_sm) ? g_off[ald_sm] : NAN, ob = g_off.count(bfs_sm) ? g_off[bfs_sm] : NAN;
            const double g_corr = g_int - (ob - oa) / 1e3;
            printf("[T4] %-20s rep=%d gap old=%+9.3f int=%+9.3f relcols=%+9.3f skewcorr=%+9.3f us (A_sm=%u off=%+.0f, B_sm=%u off=%+.0f) unset=%d/%d\n",
                   hc.name, rep, g_old, g_int, b_rel - a_rel, g_corr, ald_sm, oa, bfs_sm, ob, au, bu);
            fprintf(sum, "%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%u,%.1f,%.1f,%d,%d\n", hc.name, rep, a_rel, b_rel,
                    g_old, g_int, b_rel - a_rel, g_corr, ald_sm, bfs_sm, oa, ob, au, bu);
        }
    }
    fclose(raw); fclose(sum);
}

int main() {
    printf("# out dir: %s\n", out_dir().c_str());
    int rc = run_isolated("tick", 30, [] { stage_tick(); });
    printf("# tick rc=%d\n", rc);
    // skew + HOL in one child so HOL can use the skew map
    rc = run_isolated("skew_hol", 60, [] {
        bool ok = stage_skew_impl(0, "anchor_sm0", true);
        if (const char* far = std::getenv("TA_FAR_SM"); ok && far) stage_skew_impl((uint32_t)atoi(far), "anchor_far", false);
        stage_hol();
    });
    printf("# skew_hol rc=%d\n# DONE\n", rc);
    return 0;
}
