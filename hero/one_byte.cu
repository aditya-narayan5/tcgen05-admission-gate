// one_byte.cu — the result from the top of the blog post, in one program.
//
//   vec_add has no tensor-core code at all. Change one byte of its metadata
//   (EIATTR_VRC_CTA_INIT_COUNT, 0x00 -> 0x80) and Blackwell admits 1 CTA per SM
//   instead of 32: runtime goes from 1 ms to 10 ms. Patch the copy that
//   `cuobjdump -elf` shows you and nothing happens; the driver reads the copy in
//   the Mercury capsule (.nv.merc.nv.info.<kernel>).
//
// The program reads the cubin nvcc built from src/vec_add.cu, finds the byte in both
// copies of the kernel's metadata, patches it in memory, loads each variant with
// cuModuleLoadData and launches it. No instruction byte is changed.
//
// Usage (see the README; `make hero` builds and runs it):
//   one_byte [--cubin PATH]               the three-row table: original / wrong copy / right copy
//   one_byte --dial                       the byte as a dial: min(32, floor(128 / VRC)) CTAs per SM
//   one_byte --byte 0x30                  one value of your choice (0x00..0x80; never above 0x80)
//   one_byte --inspect                    no GPU needed: show both copies, write patched cubins to build/
//
// Build: nvcc -std=c++17 -O3 hero/one_byte.cu -lcuda -o build/one_byte
//        nvcc -std=c++17 -O3 -DONE_BYTE_INSPECT_ONLY hero/one_byte.cu -o build/one_byte_inspect   (no libcuda needed)
// Needs: a Blackwell sm_100 GPU (B200) for the GPU modes; any machine with the CUDA toolkit for --inspect.

#ifndef ONE_BYTE_INSPECT_ONLY
#include <cuda.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

// ------------------------------------------------------------------ the kernel's per-CTA record (src/vec_add.cu)
struct Rec {
    uint64_t t_pre;   // %globaltimer at CTA start
    uint64_t t_exit;  // %globaltimer at CTA end
    uint32_t smid;
};

[[maybe_unused]] static constexpr int kThreads = 32;            // vec_add is __launch_bounds__(32): one warp per CTA
static constexpr uint8_t kAttrVRC = 0x4a;      // EIATTR_VRC_CTA_INIT_COUNT
static constexpr uint8_t kFmtBVAL = 0x02;      // EIFMT_BVAL: the record carries one byte

#ifndef ONE_BYTE_INSPECT_ONLY
#define CU(call)                                                                               \
    do {                                                                                       \
        CUresult e_ = (call);                                                                  \
        if (e_ != CUDA_SUCCESS) {                                                              \
            const char* s_ = nullptr;                                                          \
            cuGetErrorName(e_, &s_);                                                           \
            fprintf(stderr, "CUDA driver error %s at %s:%d: %s\n", s_ ? s_ : "?", __FILE__,    \
                    __LINE__, #call);                                                          \
            std::exit(2);                                                                      \
        }                                                                                      \
    } while (0)
#endif

[[noreturn]] static void die(const char* msg) {
    fprintf(stderr, "error: %s\n", msg);
    std::exit(1);
}

// ------------------------------------------------------------------ ELF: find the byte in both copies
struct Section {
    std::string name;
    uint64_t offset = 0, size = 0;
};

template <typename T>
static T rd(const std::vector<uint8_t>& b, size_t off) {
    if (off + sizeof(T) > b.size()) die("truncated ELF");
    T v;
    std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

static std::vector<Section> elf_sections(const std::vector<uint8_t>& b) {
    if (b.size() < 64 || std::memcmp(b.data(), "\x7f" "ELF", 4) != 0 || b[4] != 2 || b[5] != 1)
        die("not a 64-bit little-endian ELF cubin");
    const auto shoff = rd<uint64_t>(b, 0x28);
    const auto shentsize = rd<uint16_t>(b, 0x3a);
    const auto shnum = rd<uint16_t>(b, 0x3c);
    const auto shstrndx = rd<uint16_t>(b, 0x3e);
    std::vector<Section> raw(shnum);
    std::vector<uint32_t> name_off(shnum);
    for (int i = 0; i < shnum; ++i) {
        const size_t h = shoff + size_t(i) * shentsize;
        name_off[i] = rd<uint32_t>(b, h + 0);
        raw[i].offset = rd<uint64_t>(b, h + 24);
        raw[i].size = rd<uint64_t>(b, h + 32);
    }
    const uint64_t strtab = raw.at(shstrndx).offset;
    for (int i = 0; i < shnum; ++i) raw[i].name = reinterpret_cast<const char*>(b.data() + strtab + name_off[i]);
    return raw;
}

// File offset of the VRC value byte inside one .nv.info-style section, or 0 if absent.
static size_t find_vrc(const std::vector<uint8_t>& b, const Section& s) {
    size_t p = s.offset;
    const size_t end = s.offset + s.size;
    while (p + 4 <= end) {
        const uint8_t fmt = b[p], attr = b[p + 1];
        if (fmt == kFmtBVAL && attr == kAttrVRC) return p + 2;
        p += (fmt == 0x04) ? 4 + rd<uint16_t>(b, p + 2) : 4;  // EIFMT_SVAL carries a u16 length
    }
    return 0;
}

struct Copies {
    Section info, merc;
    size_t info_off = 0, merc_off = 0;  // file offsets of the value byte
};

static Copies locate(const std::vector<uint8_t>& cubin, const std::string& kernel) {
    Copies c;
    for (const Section& s : elf_sections(cubin)) {
        if (s.name == ".nv.info." + kernel) c.info = s;
        if (s.name == ".nv.merc.nv.info." + kernel) c.merc = s;
    }
    if (c.info.name.empty()) die(("no .nv.info." + kernel + " section: is this the cubin of src/vec_add.cu?").c_str());
    if (c.merc.name.empty())
        die(("no .nv.merc.nv.info." + kernel +
             " section. This toolchain did not emit a Mercury capsule; the post used nvcc 13.1 with "
             "-gencode arch=compute_100a,code=sm_100a").c_str());
    c.info_off = find_vrc(cubin, c.info);
    c.merc_off = find_vrc(cubin, c.merc);
    if (!c.info_off || !c.merc_off) die("EIATTR_VRC_CTA_INIT_COUNT record not found in both copies");
    return c;
}

static std::vector<uint8_t> patched(std::vector<uint8_t> b, size_t off, uint8_t v) {
    b[off] = v;
    return b;
}

static void print_record(const char* label, const std::vector<uint8_t>& b, size_t off) {
    printf("  %-28s record %02x %02x %02x %02x   value byte 0x%02x at file offset 0x%zx\n", label,
           b[off - 2], b[off - 1], b[off], b[off + 1], b[off], off);
}

#ifndef ONE_BYTE_INSPECT_ONLY
// ------------------------------------------------------------------ GPU side
struct Gpu {
    CUcontext ctx = nullptr;
    int sms = 0, major = 0, minor = 0, driver = 0;
    char name[128] = {};
};

static bool open_gpu(Gpu& g) {
    if (cuInit(0) != CUDA_SUCCESS) return false;
    int n = 0;
    if (cuDeviceGetCount(&n) != CUDA_SUCCESS || n == 0) return false;
    CUdevice dev;
    CU(cuDeviceGet(&dev, 0));
    CU(cuDeviceGetName(g.name, sizeof(g.name), dev));
    CU(cuDeviceGetAttribute(&g.sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    CU(cuDeviceGetAttribute(&g.major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CU(cuDeviceGetAttribute(&g.minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    CU(cuDriverGetVersion(&g.driver));
    CU(cuDevicePrimaryCtxRetain(&g.ctx, dev));
    CU(cuCtxSetCurrent(g.ctx));
    return true;
}

struct Result {
    int occ_api = 0;          // cuOccupancyMaxActiveBlocksPerMultiprocessor
    int peak_live = 0;        // most CTAs alive at once on any SM (from the CTAs' own timestamps)
    double span_ms = 0;       // first CTA start to last CTA end, %globaltimer
    long long bad = 0;        // wrong elements in c = a + b
};

static Result run(const std::vector<uint8_t>& cubin, int grid, uint64_t hold_ns, int reps) {
    CUmodule mod;
    CUfunction fn;
    CU(cuModuleLoadData(&mod, cubin.data()));
    CU(cuModuleGetFunction(&fn, mod, "vec_add"));

    Result res;
    CU(cuOccupancyMaxActiveBlocksPerMultiprocessor(&res.occ_api, fn, kThreads, 0));

    const size_t n = size_t(grid) * kThreads;
    std::vector<float> a(n), b(n), c(n);
    for (size_t i = 0; i < n; ++i) { a[i] = float(i % 1024) * 0.25f; b[i] = 1.5f; }
    CUdeviceptr da, db, dc, dr;
    CU(cuMemAlloc(&da, n * 4)); CU(cuMemAlloc(&db, n * 4)); CU(cuMemAlloc(&dc, n * 4));
    CU(cuMemAlloc(&dr, size_t(grid) * sizeof(Rec)));
    CU(cuMemcpyHtoD(da, a.data(), n * 4)); CU(cuMemcpyHtoD(db, b.data(), n * 4));

    std::vector<Rec> rec(grid);
    std::vector<double> spans;
    for (int rep = -1; rep < reps; ++rep) {            // rep -1: warm-up with a 10 us hold
        uint64_t ns = rep < 0 ? 10'000 : hold_ns;
        CU(cuMemsetD8(dc, 0, n * 4));
        void* args[] = {&da, &db, &dc, &dr, &ns};
        CU(cuLaunchKernel(fn, grid, 1, 1, kThreads, 1, 1, 0, nullptr, args, nullptr));
        CU(cuCtxSynchronize());
        if (rep < 0) continue;

        CU(cuMemcpyDtoH(rec.data(), dr, rec.size() * sizeof(Rec)));
        CU(cuMemcpyDtoH(c.data(), dc, n * 4));
        for (size_t i = 0; i < n; ++i) res.bad += std::fabs(c[i] - (a[i] + b[i])) > 1e-6f;

        uint64_t t0 = ~0ull, t1 = 0;
        std::map<uint32_t, std::vector<std::pair<uint64_t, int>>> ev;  // per SM: (time, +1 start / -1 end)
        for (const Rec& r : rec) {
            t0 = std::min(t0, r.t_pre);
            t1 = std::max(t1, r.t_exit);
            ev[r.smid].push_back({r.t_pre, +1});
            ev[r.smid].push_back({r.t_exit, -1});
        }
        for (auto& [sm, e] : ev) {
            std::sort(e.begin(), e.end());              // at equal times, an end sorts before a start
            int live = 0;
            for (auto& [t, d] : e) res.peak_live = std::max(res.peak_live, live += d);
        }
        spans.push_back(double(t1 - t0) / 1e6);
    }
    std::sort(spans.begin(), spans.end());
    res.span_ms = spans[spans.size() / 2];             // median of the timed repetitions

    CU(cuMemFree(da)); CU(cuMemFree(db)); CU(cuMemFree(dc)); CU(cuMemFree(dr));
    CU(cuModuleUnload(mod));
    return res;
}

static int predicted_cap(int vrc) { return vrc == 0 ? 32 : std::min(32, 128 / vrc); }
#endif  // !ONE_BYTE_INSPECT_ONLY

// ------------------------------------------------------------------ modes
static int mode_inspect(const std::vector<uint8_t>& cubin, const Copies& c, const std::string& outdir) {
    printf("vec_add's EIATTR_VRC_CTA_INIT_COUNT is stored twice. Record format: 02 = EIFMT_BVAL, 4a = the attribute.\n");
    print_record(c.info.name.c_str(), cubin, c.info_off);
    print_record(c.merc.name.c_str(), cubin, c.merc_off);
    struct Out { const char* file; size_t off; } outs[] = {
        {"vec_add_info0x80.cubin", c.info_off},   // the copy cuobjdump -elf shows: no effect at runtime
        {"vec_add_merc0x80.cubin", c.merc_off},   // the copy the driver reads: 1 CTA per SM
    };
    for (const Out& o : outs) {
        const std::string path = outdir + "/" + o.file;
        auto p = patched(cubin, o.off, 0x80);
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(p.data()), p.size());
        printf("wrote %s (differs from the original in 1 byte, at 0x%zx)\n", path.c_str(), o.off);
    }
    return 0;
}

#ifndef ONE_BYTE_INSPECT_ONLY
static void print_header(const Gpu& g, int grid, double hold_ms) {
    printf("%s, %d SMs, sm_%d%d, driver API %d\n", g.name, g.sms, g.major, g.minor, g.driver);
    printf("vec_add: %d CTAs of one warp (%d per SM), each holding for %.3g ms\n\n", grid, grid / g.sms, hold_ms);
}

static int mode_trap(const Gpu& g, const std::vector<uint8_t>& cubin, const Copies& c, int reps) {
    const int grid = 10 * g.sms;
    const uint64_t hold = 1'000'000;  // 1 ms
    print_header(g, grid, 1.0);
    struct Row { const char* what; std::vector<uint8_t> bin; } rows[] = {
        {"original (nvcc output)", cubin},
        {"patch the copy cuobjdump shows", patched(cubin, c.info_off, 0x80)},
        {"patch the Mercury copy", patched(cubin, c.merc_off, 0x80)},
    };
    printf("%-32s %9s %9s %14s %14s %11s\n", "", ".nv.info", ".nv.merc", "occupancy API", "peak live/SM", "runtime");
    long long bad = 0;
    std::vector<Result> rs;
    for (const Row& r : rows) {
        Result x = run(r.bin, grid, hold, reps);
        rs.push_back(x);
        bad += x.bad;
        printf("%-32s %7s%02x %7s%02x %14d %14d %8.2f ms\n", r.what, "0x", r.bin[c.info_off], "0x",
               r.bin[c.merc_off], x.occ_api, x.peak_live, x.span_ms);
        fflush(stdout);
    }
    printf("\nThe three binaries differ by one byte; their instructions are identical. c = a + b checked: %s\n",
           bad ? "MISMATCHES" : "all correct");
    const bool ok = rs[0].occ_api == 32 && rs[1].occ_api == 32 && rs[2].occ_api == 1 && rs[2].peak_live == 1 &&
                    rs[2].span_ms > 5 * rs[0].span_ms;
    printf("%s\n", ok ? "Reproduced: only the Mercury copy of the byte matters, and it serializes the SM."
                      : "Did not reproduce the post's result on this GPU/driver. Please open an issue with this output.");
    return ok && !bad ? 0 : 3;
}

static int mode_values(const Gpu& g, const std::vector<uint8_t>& cubin, const Copies& c,
                       const std::vector<int>& values, int reps) {
    const int grid = 33 * g.sms;      // more CTAs than any cap, so every SM can fill up
    const uint64_t hold = 500'000;    // 0.5 ms
    print_header(g, grid, 0.5);
    printf("Only the Mercury copy is patched. Predicted CTAs/SM = min(32, floor(128 / VRC)).\n\n");
    printf("%6s %8s %10s %14s %14s %11s\n", "VRC", "decimal", "predicted", "occupancy API", "peak live/SM", "runtime");
    bool ok = true;
    for (int v : values) {
        Result x = run(patched(cubin, c.merc_off, uint8_t(v)), grid, hold, reps);
        const int p = predicted_cap(v);
        const bool row_ok = x.occ_api == p && x.peak_live == p && !x.bad;
        ok &= row_ok;
        printf("  0x%02x %8d %10d %14d %14d %8.2f ms %s\n", v, v, p, x.occ_api, x.peak_live, x.span_ms,
               row_ok ? "" : "  <- differs");
        fflush(stdout);
    }
    printf("\n%s\n", ok ? "Every value admitted exactly min(32, floor(128 / VRC)) CTAs per SM."
                        : "Some values differ from the prediction. Please open an issue with this output.");
    return ok ? 0 : 3;
}
#endif  // !ONE_BYTE_INSPECT_ONLY

int main(int argc, char** argv) {
    std::string cubin_path = "build/vec_add.cubin", outdir = "build";
    std::string mode = "trap";
    std::vector<int> values;
    [[maybe_unused]] int reps = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) die(("missing value after " + a).c_str()); return argv[++i]; };
        if (a == "--cubin") cubin_path = next();
        else if (a == "--out") outdir = next();
        else if (a == "--reps") reps = std::max(1, std::atoi(next().c_str()));
        else if (a == "--inspect") mode = "inspect";
        else if (a == "--dial") {
            mode = "values";
            // Every stop that the post discusses, including 42/43 (pool = 128, not 129) and the missing 13.
            values = {0x00, 0x04, 0x05, 0x09, 0x0a, 0x10, 0x20, 0x2a, 0x2b, 0x40, 0x41, 0x80};
        } else if (a == "--byte") {
            mode = "values";
            const long v = std::strtol(next().c_str(), nullptr, 0);
            // Values above 0x80 ask for more than the pool holds; a CTA could never be admitted.
            if (v < 0 || v > 0x80) die("--byte must be in 0x00..0x80");
            values.push_back(int(v));
        } else if (a == "-h" || a == "--help") {
            printf("usage: %s [--cubin PATH] [--inspect | --dial | --byte 0xNN] [--reps N] [--out DIR]\n", argv[0]);
            return 0;
        } else die(("unknown argument " + a + " (try --help)").c_str());
    }

    std::ifstream f(cubin_path, std::ios::binary);
    if (!f) die(("cannot read " + cubin_path + ". Build it first: make build/vec_add.cubin").c_str());
    const std::vector<uint8_t> cubin((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const Copies c = locate(cubin, "vec_add");
    if (cubin[c.info_off] != 0x00 || cubin[c.merc_off] != 0x00)
        die("expected VRC 0x00 in both copies of an unpatched vec_add cubin");

    if (mode == "inspect") return mode_inspect(cubin, c, outdir);
    (void)reps;

#ifdef ONE_BYTE_INSPECT_ONLY
    fprintf(stderr, "This build has no GPU support (built with -DONE_BYTE_INSPECT_ONLY). Run with --inspect, or use build/one_byte.\n");
    return 2;
#else
    Gpu g;
    if (!open_gpu(g)) {
        fprintf(stderr, "No CUDA GPU found. To see the byte without a GPU, run: %s --inspect\n", argv[0]);
        return 2;
    }
    if (g.major != 10)
        die("this needs a Blackwell datacenter GPU (sm_100, e.g. B200); the cubin is built for sm_100a");
    return mode == "trap" ? mode_trap(g, cubin, c, reps) : mode_values(g, cubin, c, values, reps);
#endif
}
