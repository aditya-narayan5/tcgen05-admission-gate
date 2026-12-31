// @name:  followup_lab
// @arch:  sm_100a
// @flags: -lcuda
// rev: 2 (sass: pass resolved exe path to ncu / cuda-gdb)
//
// followup_lab.cu - Pre-publication follow-up checks on B200 (sm_100a).
// Cubins come from tools/build_followup_cubins.py (build/followup_cubins.h); every
// patched case differs from its nvcc original only in EIATTR_VRC_CTA_INIT_COUNT bytes.
//
//   sass   : executed SASS of the loaded (finalized) code, via ncu source page and
//            cuda-gdb disassembly at kernel entry, for plain/dormant/relinquish-only/
//            vec_add originals and their VRC-patched twins.
//   caps   : live residency for VRC 0x04..0x09 at 33 CTAs/SM (caps 32,25,21,18,16,14);
//            merc-only vs nv.info-only reverse patch of k_dormant;
//            relinquish-only kernel charged 0x40 vs 0x80 (release is hard-coded 0x80).
//   vecadd : vec_add with NO hold (pure memory-bound), VRC 0x00 vs 0x80, device time.
//
// Safety: patch_kernels kernels are always launched with arm = 0 (no TMEM alloc/dealloc
// ever executes). Every GPU case runs in a forked child with a hard timeout.
//
// Build: nvcc -std=c++17 -O3 -gencode arch=compute_100a,code=sm_100a src/followup_lab.cu -lcuda -o build/followup_lab
// Run:   OUT_DIR=out ./build/followup_lab all

#include <cuda.h>

#include <algorithm>
#include <chrono>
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
#include <vector>

#include "../build/followup_cubins.h"

namespace fs = std::filesystem;

struct Rec {  // layout of patch_kernels.cu::Rec
    unsigned long long t_pre, t_alloc, t_del, t_rel, t_exit;
    uint32_t smid, addr;
};
struct VRec {  // layout of vec_add.cu::Rec
    uint64_t t_pre, t_exit;
    uint32_t smid;
};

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
static std::string out_path(const char* n) { return (out_dir() / n).string(); }

static const FCase& find_case(const char* id) {
    for (const auto& c : kFCases) if (!strcmp(c.id, id)) return c;
    fprintf(stderr, "unknown case %s\n", id); _exit(2);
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

struct Ctx { CUdevice dev; CUcontext ctx; int sms; };
static Ctx init_ctx() {
    Ctx c{};
    CK(cuInit(0)); CK(cuDeviceGet(&c.dev, 0));
    CK(cuDevicePrimaryCtxRetain(&c.ctx, c.dev)); CK(cuCtxSetCurrent(c.ctx));
    CK(cuDeviceGetAttribute(&c.sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, c.dev));
    return c;
}
static CUfunction load(const FCase& fc, CUmodule* mod) {
    CUfunction fn;
    CK(cuModuleLoadData(mod, fc.data)); CK(cuModuleGetFunction(&fn, *mod, fc.kernel));
    return fn;
}

// Live residency from in-kernel [t_pre, t_exit] intervals (exit before start on ties).
static void live_stats(const std::vector<Rec>& v, int& max_live, double& span_us,
                       std::map<int, int>& per_sm_hist) {
    std::map<uint32_t, std::vector<std::pair<unsigned long long, int>>> ev;
    unsigned long long t0 = ~0ull, t1 = 0;
    std::map<uint32_t, int> cnt;
    for (const Rec& r : v) {
        ev[r.smid].push_back({r.t_pre, +1}); ev[r.smid].push_back({r.t_exit, -1});
        t0 = std::min(t0, r.t_pre); t1 = std::max(t1, r.t_exit); cnt[r.smid]++;
    }
    max_live = 0;
    for (auto& [sm, e] : ev) {
        std::sort(e.begin(), e.end());
        int cur = 0;
        for (auto& x : e) { cur += x.second; max_live = std::max(max_live, cur); }
    }
    span_us = (t1 - t0) / 1e3;
    per_sm_hist.clear();
    for (auto& [sm, n] : cnt) per_sm_hist[n]++;
}

// ---------------------------------------------------------------- stage: caps
static void caps_case(const char* id, int bps, unsigned long long hold_ns, int reps, const char* csv) {
    Ctx c = init_ctx();
    const FCase& fc = find_case(id);
    CUmodule mod; CUfunction fn = load(fc, &mod);
    int occ = -1; CK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 32, 0));
    const int grid = bps * c.sms;
    CUdeviceptr d; CK(cuMemAlloc(&d, grid * sizeof(Rec)));
    std::vector<Rec> h(grid);
    for (int rep = -1; rep < reps; ++rep) {
        unsigned long long hold = rep < 0 ? 10'000ull : hold_ns;
        int arm = 0;  // SAFETY: never execute tcgen05.alloc/dealloc
        void* p = (void*)d; void* args[] = {&p, &hold, &arm};
        CK(cuMemsetD8(d, 0, grid * sizeof(Rec)));
        CK(cuLaunchKernel(fn, grid, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
        CK(cuCtxSynchronize());
        if (rep < 0) continue;
        CK(cuMemcpyDtoH(h.data(), d, grid * sizeof(Rec)));
        int max_live; double span; std::map<int, int> hist;
        live_stats(h, max_live, span, hist);
        std::string hs;
        for (auto& [n, k] : hist) hs += std::to_string(k) + "x" + std::to_string(n) + " ";
        const int cap = fc.new_vrc ? std::min(32, 128 / fc.new_vrc) : 32;
        printf("[CAPS] %-20s %-9s vrc=0x%02x  floor128=%2d  occ_api=%2d  max_live=%2d  span=%9.1f us  "
               "grid=%d (%d/SM)  ctas/SM: %s\n", id, fc.mode, fc.new_vrc, cap, occ, max_live, span,
               grid, bps, hs.c_str());
        FILE* f = fopen(csv, "a");
        fprintf(f, "%s,%s,%s,0x%02x,%d,%d,%d,%d,%llu,%d,%.3f\n", id, fc.kernel, fc.mode, fc.new_vrc,
                cap, occ, max_live, bps, hold_ns, rep, span);
        fclose(f);
    }
    _exit(0);
}

static void stage_caps() {
    printf("\n===== STAGE caps =====\n");
    const std::string csv = out_path("followup_caps.csv");
    FILE* f = fopen(csv.c_str(), "w");
    fprintf(f, "id,kernel,mode,vrc,floor128_cap,occ_api,max_live_per_sm,bps,hold_ns,rep,span_us\n");
    fclose(f);
    // A. live caps above 12 (grid 33/SM so the grid never caps residency)
    for (int v = 4; v <= 9; ++v) {
        char id[32]; snprintf(id, sizeof id, "F_plain_0x%02x", v);
        run_isolated(id, 30, [&] { caps_case(id, 33, 500'000ull, 2, csv.c_str()); });
    }
    run_isolated("plain_orig", 30, [&] { caps_case("F_plain_orig", 33, 500'000ull, 2, csv.c_str()); });
    // B. single-byte reverse patch: which copy does the loader honour?
    for (const char* id : {"F_dormant_orig", "F_dormant_merc0x00", "F_dormant_info0x00", "F_plain_merc0x80"})
        run_isolated(id, 60, [&] { caps_case(id, 10, 1'000'000ull, 2, csv.c_str()); });
    // C. charge != release: relinquish-only charged 0x40 vs 0x80 (UVIRTCOUNT releases 0x80)
    for (const char* id : {"F_relonly_orig", "F_relonly_0x80", "F_relonly_0x40"})
        run_isolated(id, 30, [&] { caps_case(id, 33, 500'000ull, 2, csv.c_str()); });
}

// ---------------------------------------------------------------- stage: vecadd (no hold)
static void vecadd_case(const char* id, int log2n, int reps, const char* csv) {
    Ctx c = init_ctx();
    const FCase& fc = find_case(id);
    CUmodule mod; CUfunction fn = load(fc, &mod);
    int occ = -1; CK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 32, 0));
    const size_t n = size_t(1) << log2n;
    const unsigned grid = unsigned(n / 32);
    CUdeviceptr a, b, o, r;
    CK(cuMemAlloc(&a, n * 4)); CK(cuMemAlloc(&b, n * 4)); CK(cuMemAlloc(&o, n * 4));
    CK(cuMemAlloc(&r, size_t(grid) * sizeof(VRec)));
    CK(cuMemsetD32(a, 0x3f800000u, n)); CK(cuMemsetD32(b, 0x40000000u, n));  // 1.0f, 2.0f
    CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
    uint64_t ns = 0;
    void* pa = (void*)a; void* pb = (void*)b; void* po = (void*)o; void* pr = (void*)r;
    void* args[] = {&pa, &pb, &po, &pr, &ns};
    std::vector<double> ms;
    for (int rep = -2; rep < reps; ++rep) {
        CK(cuEventRecord(e0, nullptr));
        CK(cuLaunchKernel(fn, grid, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
        CK(cuEventRecord(e1, nullptr));
        CK(cuEventSynchronize(e1));
        float t; CK(cuEventElapsedTime(&t, e0, e1));
        if (rep >= 0) ms.push_back(t);
    }
    std::vector<float> hc(n);
    CK(cuMemcpyDtoH(hc.data(), o, n * 4));
    size_t bad = 0; for (float x : hc) bad += (x != 3.0f);
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    const double gbs = 3.0 * n * 4 / (med * 1e-3) / 1e9;
    printf("[VECADD] %-18s vrc=0x%02x  occ_api=%2d  n=2^%d  grid=%u  median=%.4f ms  min=%.4f  max=%.4f  "
           "eff_BW=%.0f GB/s  bad=%zu\n", id, fc.new_vrc, occ, log2n, grid, med, ms.front(), ms.back(), gbs, bad);
    FILE* f = fopen(csv, "a");
    for (size_t i = 0; i < ms.size(); ++i)
        fprintf(f, "%s,0x%02x,%d,%d,%u,%zu,%.5f,%zu\n", id, fc.new_vrc, occ, log2n, grid, i, ms[i], bad);
    fclose(f);
    _exit(bad ? 30 : 0);
}

static void stage_vecadd() {
    printf("\n===== STAGE vecadd (hold = 0) =====\n");
    const std::string csv = out_path("followup_vecadd_nohold.csv");
    FILE* f = fopen(csv.c_str(), "w");
    fprintf(f, "id,vrc,occ_api,log2n,grid,rep,ms,bad\n");
    fclose(f);
    for (int log2n : {20, 24, 26})
        for (const char* id : {"F_vecadd_orig", "F_vecadd_merc0x80"})
            run_isolated(id, 60, [&] { vecadd_case(id, log2n, 7, csv.c_str()); });
}

// ---------------------------------------------------------------- stage: sass
// Child: launch each SASS target exactly once (tiny grid, no hold) so ncu / cuda-gdb see them.
static void sass_child() {
    Ctx c = init_ctx();
    (void)c;
    for (const char* id : {"F_plain_orig", "F_plain_merc0x80", "F_dormant_orig", "F_dormant_merc0x00",
                           "F_relonly_orig", "F_relonly_0x80"}) {
        const FCase& fc = find_case(id);
        CUmodule mod; CUfunction fn = load(fc, &mod);
        CUdeviceptr d; CK(cuMemAlloc(&d, 4 * sizeof(Rec)));
        unsigned long long hold = 0; int arm = 0;
        void* p = (void*)d; void* args[] = {&p, &hold, &arm};
        CK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
        CK(cuCtxSynchronize());
        printf("[SASS-CHILD] launched %s (%s)\n", id, fc.kernel);
        CK(cuMemFree(d)); CK(cuModuleUnload(mod));
    }
    for (const char* id : {"F_vecadd_orig", "F_vecadd_merc0x80"}) {
        const FCase& fc = find_case(id);
        CUmodule mod; CUfunction fn = load(fc, &mod);
        CUdeviceptr a, r; CK(cuMemAlloc(&a, 32 * 4)); CK(cuMemAlloc(&r, sizeof(VRec)));
        CK(cuMemsetD32(a, 0, 32));
        uint64_t ns = 0; void* pa = (void*)a; void* pr = (void*)r;
        void* args[] = {&pa, &pa, &pa, &pr, &ns};
        CK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
        CK(cuCtxSynchronize());
        printf("[SASS-CHILD] launched %s (%s)\n", id, fc.kernel);
        CK(cuMemFree(a)); CK(cuMemFree(r)); CK(cuModuleUnload(mod));
    }
}

static void sh(const std::string& cmd) {
    printf("+ %s\n", cmd.c_str()); fflush(stdout);
    int rc = system(cmd.c_str());
    printf("[sh] exit=%d\n", rc); fflush(stdout);
}

static void stage_sass() {
    printf("\n===== STAGE sass (executed code) =====\n");
    const std::string ncu_out = out_path("followup_sass_ncu.csv");
    const std::string gdb_out = out_path("followup_sass_cudagdb.txt");
    const std::string exe = fs::read_symlink("/proc/self/exe").string();
    const std::string find_ncu =
        "NCU=$(command -v ncu || find /usr/local/cuda* /opt/nvidia -name ncu -type f 2>/dev/null | head -n1); ";
    // (1) Nsight Compute source page, SASS view, of the code actually loaded on the GPU.
    sh(find_ncu + "timeout 240 \"$NCU\" --clock-control none --section SourceCounters --page source "
       "--print-source sass --csv '" + exe + "' sass_child > '" + ncu_out + "' 2>&1; "
       "echo lines=$(wc -l < '" + ncu_out + "'); grep -c -E 'UVIRTCOUNT|UTCATOMSWS' '" + ncu_out + "'");
    // (2) cuda-gdb: break at each kernel launch, disassemble from the entry PC.
    std::string gdb = "GDB=$(command -v cuda-gdb || find /usr/local/cuda* -name cuda-gdb -type f 2>/dev/null | head -n1); "
                      "timeout 240 \"$GDB\" -batch -q -ex 'set cuda break_on_launch application' -ex 'run'";
    for (int i = 0; i < 8; ++i) gdb += " -ex 'info cuda kernels' -ex 'x/160i $pc' -ex 'continue'";
    gdb += " --args '" + exe + "' sass_child > '" + gdb_out + "' 2>&1; echo lines=$(wc -l < '" + gdb_out + "')";
    sh(gdb);
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (mode == "sass_child") { sass_child(); return 0; }
    printf("# followup_lab rev2  out_dir=%s\n", out_dir().c_str());
    if (mode == "all" || mode == "caps") stage_caps();
    if (mode == "all" || mode == "vecadd") stage_vecadd();
    if (mode == "all" || mode == "sass") stage_sass();
    printf("\n# done\n");
    return 0;
}
