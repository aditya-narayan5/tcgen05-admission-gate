// @name:  vrc_sweep
// @arch:  sm_100a
// @flags: -lcuda
// rev: 1
//
// vrc_sweep.cu - Exhaustive admission-dial sweep on B200 (sm_100a): EVERY
// EIATTR_VRC_CTA_INIT_COUNT value 0x00..0x80 on k_plain (both .nv.info and .nv.merc.nv.info).
//
// The base cubin comes from tools/build_sweep_cubins.py (build/sweep_cubin.h), which checked
// that writing value v at the two payload offsets is byte-identical to the cuobjdump-verified
// nvinfo_patch.patch_attr output for all 129 values. Values > 0x80 are never generated.
//
// Per value: occupancy API + live residency from in-kernel %globaltimer intervals at 33 CTAs/SM
// (grid never caps residency at 32), hold 500 us, 2 reps after a short warm-up.
// Two independent checks against min(32, floor(128 / v)) (v = 0 -> 32):
//   (a) occ_api and max_live_per_sm equal the cap, and every SM reaches it (min_sm_peak),
//   (b) span ~= ceil(33 / cap) waves x 500 us.
//
// Safety: k_plain never executes tcgen05 (arm = 0); values are processed in forked groups of
// 16 with a hard timeout; a failed group is retried one value per child.
//
// Build: nvcc -std=c++17 -O3 -gencode arch=compute_100a,code=sm_100a src/vrc_sweep.cu -lcuda -o build/vrc_sweep
// Run:   OUT_DIR=out ./build/vrc_sweep

#include <cuda.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cmath>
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
#include <vector>

#include "../build/sweep_cubin.h"

namespace fs = std::filesystem;

struct Rec {  // layout of patch_kernels.cu::Rec
    unsigned long long t_pre, t_alloc, t_del, t_rel, t_exit;
    uint32_t smid, addr;
};

constexpr int kBps = 33;
constexpr unsigned long long kHoldNs = 500'000ull;
constexpr int kReps = 2;
constexpr int kVmax = 0x80;  // never above: pool is 128
constexpr int kGroup = 16;

#define CK(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) { const char* _s = nullptr; \
    cuGetErrorName(_r, &_s); fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, _s ? _s : "?"); \
    _exit(20); } } while (0)

static fs::path out_dir() {
    // Output directory: $OUT_DIR if set (created if missing), else the current directory.
    static const fs::path dir = [] {
        std::error_code ec;
        if (const char* d = std::getenv("OUT_DIR"); d && *d) { fs::create_directories(d, ec); return fs::path(d); }
        return fs::current_path(ec);
    }();
    return dir;
}

template <typename Fn>
static int run_isolated(const char* label, int timeout_s, Fn&& fn) {
    fflush(stdout); fflush(stderr);
    pid_t pid = fork();
    if (pid == 0) { fn(); fflush(stdout); fflush(stderr); _exit(0); }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    int st = 0;
    while (true) {
        if (waitpid(pid, &st, WNOHANG) == pid) return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
        if (std::chrono::steady_clock::now() >= deadline) {
            printf("[TIMEOUT] %s after %d s -> SIGKILL\n", label, timeout_s);
            kill(pid, SIGKILL); waitpid(pid, &st, 0); return 124;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

static int expected_cap(int v) { return v ? std::min(32, 128 / v) : 32; }

// Per-SM peak live CTAs from [t_pre, t_exit] (exit before start on ties).
static void live_stats(const std::vector<Rec>& v, int& max_live, int& min_sm_peak, int& n_sms,
                       double& span_us) {
    std::map<uint32_t, std::vector<std::pair<unsigned long long, int>>> ev;
    unsigned long long t0 = ~0ull, t1 = 0;
    for (const Rec& r : v) {
        ev[r.smid].push_back({r.t_pre, +1}); ev[r.smid].push_back({r.t_exit, -1});
        t0 = std::min(t0, r.t_pre); t1 = std::max(t1, r.t_exit);
    }
    max_live = 0; min_sm_peak = 1 << 30; n_sms = int(ev.size());
    for (auto& [sm, e] : ev) {
        std::sort(e.begin(), e.end());
        int cur = 0, peak = 0;
        for (auto& x : e) { cur += x.second; peak = std::max(peak, cur); }
        max_live = std::max(max_live, peak); min_sm_peak = std::min(min_sm_peak, peak);
    }
    span_us = (t1 - t0) / 1e3;
}

static void sweep_child(int v_lo, int v_hi, const char* csv) {
    CUdevice dev; CUcontext ctx; int sms = 0;
    CK(cuInit(0)); CK(cuDeviceGet(&dev, 0));
    CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
    CK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    if (v_lo == 0) {
        int drv = 0; char name[128] = {};
        CK(cuDriverGetVersion(&drv)); CK(cuDeviceGetName(name, sizeof name, dev));
        printf("# device=%s  SMs=%d  cuDriverGetVersion=%d\n", name, sms, drv);
    }
    const int grid = kBps * sms;
    CUdeviceptr d; CK(cuMemAlloc(&d, grid * sizeof(Rec)));
    std::vector<Rec> h(grid);
    std::vector<unsigned char> img(kSweepBase, kSweepBase + sizeof(kSweepBase));
    for (int v = v_lo; v <= v_hi; ++v) {
        for (size_t o : kSweepVrcOff)
            for (int b = 0; b < kSweepVrcLen; ++b) img[o + b] = (unsigned char)((unsigned)v >> (8 * b));
        CUmodule mod; CUfunction fn;
        CK(cuModuleLoadData(&mod, img.data())); CK(cuModuleGetFunction(&fn, mod, kSweepKernel));
        int occ = -1; CK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 32, 0));
        const int cap = expected_cap(v);
        const int waves = (kBps + cap - 1) / cap;
        for (int rep = -1; rep < kReps; ++rep) {
            unsigned long long hold = rep < 0 ? 10'000ull : kHoldNs;
            int arm = 0;  // SAFETY: never execute tcgen05.alloc/dealloc
            void* p = (void*)d; void* args[] = {&p, &hold, &arm};
            CK(cuMemsetD8(d, 0, grid * sizeof(Rec)));
            CK(cuLaunchKernel(fn, grid, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
            CK(cuCtxSynchronize());
            if (rep < 0) continue;
            CK(cuMemcpyDtoH(h.data(), d, grid * sizeof(Rec)));
            int max_live, min_peak, n_sms; double span;
            live_stats(h, max_live, min_peak, n_sms, span);
            const int waves_meas = int(std::lround(span / (kHoldNs / 1e3)));
            const bool ok = occ == cap && max_live == cap && waves_meas == waves;
            printf("[SWEEP] vrc=0x%02x (%3d)  cap=%2d  occ_api=%2d  max_live=%2d  min_sm_peak=%2d  sms=%d  "
                   "span=%8.1f us  waves exp/meas=%2d/%2d  %s\n", v, v, cap, occ, max_live, min_peak,
                   n_sms, span, waves, waves_meas, ok ? "OK" : "MISMATCH");
            FILE* f = fopen(csv, "a");
            fprintf(f, "%d,0x%02x,%d,%d,%d,%d,%d,%d,%llu,%d,%.3f,%d,%d,%d\n", v, v, cap, occ, max_live,
                    min_peak, n_sms, kBps, kHoldNs, rep, span, waves, waves_meas, ok ? 1 : 0);
            fclose(f);
        }
        CK(cuModuleUnload(mod));
    }
    _exit(0);
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // NB: no CUDA call in the parent (fork after cuInit is unsupported); children init their own.
    const std::string csv = (out_dir() / "vrc_sweep.csv").string();
    printf("# vrc_sweep rev1  out=%s\n", csv.c_str());
    printf("# k_plain, both sections, 0x00..0x%02x, %d CTAs/SM, hold %llu ns, %d reps\n",
           kVmax, kBps, kHoldNs, kReps);
    FILE* f = fopen(csv.c_str(), "w");
    fprintf(f, "vrc_dec,vrc_hex,expected_cap,occ_api,max_live_per_sm,min_sm_peak,sms_seen,bps,hold_ns,"
               "rep,span_us,waves_expected,waves_measured,ok\n");
    fclose(f);
    int failed_groups = 0;
    for (int lo = 0; lo <= kVmax; lo += kGroup) {
        const int hi = std::min(kVmax, lo + kGroup - 1);
        char label[48]; snprintf(label, sizeof label, "group 0x%02x..0x%02x", lo, hi);
        int rc = run_isolated(label, 60, [&] { sweep_child(lo, hi, csv.c_str()); });
        if (rc != 0) {
            ++failed_groups;
            printf("[WARN] %s rc=%d -> retry one value per child (rows may repeat; dedupe on vrc,rep)\n", label, rc);
            for (int v = lo; v <= hi; ++v) {
                char l2[32]; snprintf(l2, sizeof l2, "vrc 0x%02x", v);
                int r2 = run_isolated(l2, 30, [&] { sweep_child(v, v, csv.c_str()); });
                if (r2 != 0) printf("[FAIL] %s rc=%d\n", l2, r2);
            }
        }
    }
    printf("\n# done  failed_groups=%d\n", failed_groups);
    return 0;
}
