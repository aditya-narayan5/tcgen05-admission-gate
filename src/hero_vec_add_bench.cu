// @name:  hero_vec_add_bench
// @arch:  sm_100a
// @flags: -lcuda
//
// Measures the exact presentation vec_add kernel (src/vec_add.cu) on B200 under:
//   - VEC_ADD_0x00 : original compiled cubin (EIATTR_VRC_CTA_INIT_COUNT = 0x00)
//   - VEC_ADD_0x80 : 1-byte patch in .nv.merc.nv.info.vec_add (0x00 -> 0x80), 0-byte SASS diff
//
// Outputs to $OUT_DIR:
//   - hero_vec_add_grid1480W1000.csv  (exact 14-col schema matching probe_grid1480W1000.csv)
//   - hero_vec_add_summary.csv        (per-rep summary: occ_api, max_live, overlap_pairs, span_us)

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "../build/hero_vec_add_cubins.h"

namespace fs = std::filesystem;

struct Rec {
    uint64_t t_pre;
    uint64_t t_exit;
    uint32_t smid;
};

#define CU_CHECK(call)                                                  \
do {                                                                    \
    CUresult err_ = (call);                                             \
    if (err_ != CUDA_SUCCESS) {                                         \
        const char* s_ = nullptr; cuGetErrorName(err_, &s_);            \
        fprintf(stderr, "CU Error at %s:%d: %s -> %s (%d)\n",           \
                __FILE__, __LINE__, #call, s_ ? s_ : "?", int(err_));   \
        std::exit(2);                                                   \
    }                                                                   \
} while (0)

// Output directory: $OUT_DIR if set (created if missing), else the current directory.
static const fs::path& run_dir() {
    static const fs::path dir = [] {
        std::error_code ec;
        if (const char* d = std::getenv("OUT_DIR"); d && *d) { fs::create_directories(d, ec); return fs::path(d); }
        return fs::current_path(ec);
    }();
    return dir;
}

static FILE* open_file(const std::string& path, const char* mode) {
    FILE* f = fopen(path.c_str(), mode);
    if (!f) { perror(path.c_str()); std::exit(3); }
    return f;
}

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
        std::vector<std::pair<uint64_t, int>> ev;
        for (const Rec* r : list) { ev.push_back({r->t_pre, +1}); ev.push_back({r->t_exit, -1}); }
        std::sort(ev.begin(), ev.end());
        int cur = 0;
        for (auto& e : ev) { cur += e.second; max_conc = std::max(max_conc, cur); }
    }
}

int main(int argc, char** argv) {
    int bps = (argc > 1) ? std::atoi(argv[1]) : 10;
    int hold_us = (argc > 2) ? std::atoi(argv[2]) : 1000;
    int reps = (argc > 3) ? std::atoi(argv[3]) : 3;

    CU_CHECK(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    CU_CHECK(cuDeviceGet(&dev, 0));
    CU_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU_CHECK(cuCtxSetCurrent(ctx));

    char dev_name[128] = {};
    int num_sms = 0, drv_ver = 0;
    CU_CHECK(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    CU_CHECK(cuDeviceGetAttribute(&num_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    CU_CHECK(cuDriverGetVersion(&drv_ver));

    const int grid = bps * num_sms;
    const int threads = 32;
    const size_t n_elems = size_t(grid) * threads;
    printf("GPU: %s | SMs: %d | grid: %d (%d/SM) | hold: %d us | reps: %d | driverAPI: %d | patch_off: 0x%zx\n",
           dev_name, num_sms, grid, bps, hold_us, reps, drv_ver, kHeroPatchFileOffset);

    std::vector<float> h_a(n_elems), h_b(n_elems), h_c(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
        h_a[i] = float(i % 1024) * 0.25f;
        h_b[i] = 1.5f;
    }

    CUdeviceptr d_a = 0, d_b = 0, d_c = 0, d_out = 0;
    CU_CHECK(cuMemAlloc(&d_a, n_elems * sizeof(float)));
    CU_CHECK(cuMemAlloc(&d_b, n_elems * sizeof(float)));
    CU_CHECK(cuMemAlloc(&d_c, n_elems * sizeof(float)));
    CU_CHECK(cuMemAlloc(&d_out, size_t(grid) * sizeof(Rec)));
    CU_CHECK(cuMemcpyHtoD(d_a, h_a.data(), n_elems * sizeof(float)));
    CU_CHECK(cuMemcpyHtoD(d_b, h_b.data(), n_elems * sizeof(float)));

    std::string trace_path = (run_dir() / "hero_vec_add_grid1480W1000.csv").string();
    std::string sum_path   = (run_dir() / "hero_vec_add_summary.csv").string();

    FILE* f_trace = open_file(trace_path, "w");
    fprintf(f_trace, "exp,variant,ncols,hold_us,grid,rep,block,smid,t_pre,t_alloc,t_rel,t_del,t_exit,addr\n");
    FILE* f_sum = open_file(sum_path, "w");
    fprintf(f_sum, "id,kernel,old_vrc,new_vrc,status,occ_api,max_live_per_sm,overlap_pairs,span_us,verified\n");

    std::vector<Rec> h_rec(grid);

    for (const HeroCubinCase& tc : kHeroCases) {
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        CU_CHECK(cuModuleLoadData(&mod, tc.data));
        CU_CHECK(cuModuleGetFunction(&fn, mod, "vec_add"));

        int occ = -1;
        CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, threads, 0));

        for (int rep = -1; rep < reps; ++rep) {
            uint64_t hold_ns = (rep < 0) ? 10'000ull : uint64_t(hold_us) * 1000ull;
            CU_CHECK(cuMemsetD8(d_c, 0, n_elems * sizeof(float)));
            CU_CHECK(cuMemsetD8(d_out, 0, size_t(grid) * sizeof(Rec)));

            void* pa = reinterpret_cast<void*>(d_a);
            void* pb = reinterpret_cast<void*>(d_b);
            void* pc = reinterpret_cast<void*>(d_c);
            void* po = reinterpret_cast<void*>(d_out);
            void* args[] = { &pa, &pb, &pc, &po, &hold_ns };

            CU_CHECK(cuLaunchKernel(fn, grid, 1, 1, threads, 1, 1, 0, nullptr, args, nullptr));
            CU_CHECK(cuCtxSynchronize());
            if (rep < 0) continue;

            CU_CHECK(cuMemcpyDtoH(h_rec.data(), d_out, size_t(grid) * sizeof(Rec)));
            CU_CHECK(cuMemcpyDtoH(h_c.data(), d_c, n_elems * sizeof(float)));

            int bad = 0;
            for (size_t i = 0; i < n_elems; ++i) {
                if (std::fabs(h_c[i] - (h_a[i] + h_b[i])) > 1e-6f) ++bad;
            }

            uint64_t t0 = ~0ull, t1 = 0;
            for (const Rec& r : h_rec) { t0 = std::min(t0, r.t_pre); t1 = std::max(t1, r.t_exit); }
            long long pairs = 0;
            int max_live = 0;
            overlap_stats(h_rec, pairs, max_live);
            double span_us = double(t1 - t0) / 1e3;

            int sm19_cnt = 0;
            for (const Rec& r : h_rec) if (r.smid == 19) ++sm19_cnt;

            printf("[HERO] %-14s 0x%02x->0x%02x rep=%d  occ=%2d  max_live=%2d  pairs=%5lld  span=%8.3f us  sm19=%d  bad=%d\n",
                   tc.variant, tc.old_vrc, tc.new_vrc, rep, occ, max_live, pairs, span_us, sm19_cnt, bad);

            fprintf(f_sum, "%s,vec_add,0x%02x,0x%02x,OK,%d,%d,%lld,%.3f,%d\n",
                    tc.variant, tc.old_vrc, tc.new_vrc, occ, max_live, pairs, span_us, bad == 0 ? 1 : 0);

            for (int b = 0; b < grid; ++b) {
                const Rec& r = h_rec[b];
                fprintf(f_trace, "HERO,%s,0,%d,%d,%d,%d,%u,%llu,,,,%llu,\n",
                        tc.variant, hold_us, grid, rep, b, r.smid,
                        static_cast<unsigned long long>(r.t_pre - t0),
                        static_cast<unsigned long long>(r.t_exit - t0));
            }
        }
        CU_CHECK(cuModuleUnload(mod));
    }

    fclose(f_trace);
    fclose(f_sum);
    CU_CHECK(cuMemFree(d_a));
    CU_CHECK(cuMemFree(d_b));
    CU_CHECK(cuMemFree(d_c));
    CU_CHECK(cuMemFree(d_out));
    CU_CHECK(cuDevicePrimaryCtxRelease(dev));
    printf("Wrote %s and %s\n", trace_path.c_str(), sum_path.c_str());
    return 0;
}
