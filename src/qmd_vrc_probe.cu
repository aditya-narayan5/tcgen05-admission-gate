// @name:  qmd_vrc_probe
// @arch:  sm_100a
// @flags: -lcuda -ldl
//
// Directly observes on Blackwell (B200):
//   1. Live 384-byte QMDV04_01 (and QMDV05_00 fallback) descriptors written by
//      libcuda.so in both [heap] and GPU-mapped /dev/nvidiactl DMA buffers for
//      5 in-memory 1-byte-patched vec_add cubins (.nv.merc.nv.info @ 0x111e):
//      EIATTR_VRC_CTA_INIT_COUNT = 0x00, 0x10, 0x30 (48), 0x31 (49), 0x80.
//   2. Both direct cuLaunchKernel (captured immediately after each launch) and
//      CUDA Graph instantiation/launch (with a trailing sentinel node so all 5
//      measured nodes are interior nodes with identical graph-chaining bits).
//   3. Live GPU-resident finalized SASS bytes read directly from each variant's
//      QMD PROGRAM_ADDRESS via device LDG, compared bit-for-bit across all 5
//      variants and against offline .text.vec_add (896 B = 56 SASS insns).

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <link.h>
#include <setjmp.h>
#include <signal.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "../build/hero_vec_add_cubins.h"

static constexpr size_t kTextFileOffset = 0x700u;
static constexpr size_t kTextSizeBytes  = 0x380u;  // 896 bytes = 56 SASS instructions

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

static sigjmp_buf g_jmp;
static volatile sig_atomic_t g_in_probe = 0;

static void fault_handler(int) {
    if (g_in_probe) {
        g_in_probe = 0;
        siglongjmp(g_jmp, 1);
    }
    _exit(128 + SIGSEGV);
}

struct Vma {
    uintptr_t start = 0;
    uintptr_t end   = 0;
    std::string perms;
    uint64_t offset = 0;
    std::string path;
    uint64_t rss_kb = 0;
    std::string vmflags;
};

static std::vector<Vma> parse_smaps() {
    std::vector<Vma> out;
    std::ifstream f("/proc/self/smaps");
    std::string line;
    Vma cur;
    bool have = false;
    while (std::getline(f, line)) {
        if (!line.empty() && std::isxdigit(static_cast<unsigned char>(line[0])) && line.find('-') != std::string::npos) {
            if (have) out.push_back(cur);
            cur = Vma{};
            have = true;
            unsigned long long s = 0, e = 0, off = 0;
            char perms[16] = {};
            char dev[32] = {};
            unsigned long long inode = 0;
            int n = 0;
            if (sscanf(line.c_str(), "%llx-%llx %15s %llx %31s %llu %n",
                       &s, &e, perms, &off, dev, &inode, &n) >= 5) {
                cur.start = static_cast<uintptr_t>(s);
                cur.end = static_cast<uintptr_t>(e);
                cur.perms = perms;
                cur.offset = off;
                if (n > 0 && static_cast<size_t>(n) < line.size()) {
                    std::string p = line.substr(n);
                    size_t first = p.find_first_not_of(" \t");
                    if (first != std::string::npos) cur.path = p.substr(first);
                }
            }
        } else if (have && line.rfind("Rss:", 0) == 0) {
            unsigned long long kb = 0;
            sscanf(line.c_str() + 4, "%llu", &kb);
            cur.rss_kb = kb;
        } else if (have && line.rfind("VmFlags:", 0) == 0) {
            cur.vmflags = line.substr(8);
        }
    }
    if (have) out.push_back(cur);
    return out;
}

struct CapturedQmd {
    int qmd_ver = 0;  // 500 for QMDV05_00, 401 for QMDV04_01
    uintptr_t host_va = 0;
    std::string vma_path;
    size_t vma_size = 0;
    uint32_t gx = 0;
    std::array<uint32_t, 96> dw{};
};

static inline uint32_t bits(uint32_t w, int hi, int lo) {
    uint32_t mask = (hi - lo == 31) ? 0xffffffffu : ((1u << (hi - lo + 1)) - 1u);
    return (w >> lo) & mask;
}

static uint64_t qmd_prog_va(const CapturedQmd& q) {
    if (q.qmd_ver == 500) {
        uint64_t lo = q.dw[32];
        uint64_t hi = bits(q.dw[33], 20, 0);
        return ((hi << 32) | lo) << 4;
    } else {
        uint64_t lo = q.dw[38];
        uint64_t hi = bits(q.dw[39], 24, 0);
        return (hi << 32) | lo;
    }
}

static void print_qmd_summary(const char* label, uint8_t expected_vrc, const CapturedQmd& q) {
    if (q.qmd_ver == 401) {
        uint32_t qtype = bits(q.dw[0], 25, 23);
        uint32_t maj   = bits(q.dw[18], 7, 4);
        uint32_t min   = bits(q.dw[18], 3, 0);
        uint32_t sass  = bits(q.dw[16], 31, 24);
        uint32_t smem  = bits(q.dw[18], 25, 8);
        uint32_t free_slots = bits(q.dw[35], 27, 20);
        uint32_t bx    = bits(q.dw[36], 15, 0);
        uint32_t by    = bits(q.dw[36], 31, 16);
        uint32_t bz    = bits(q.dw[37], 7, 0);
        uint32_t vrc   = bits(q.dw[37], 15, 8);
        uint32_t regs  = bits(q.dw[37], 24, 16);
        uint32_t bars  = bits(q.dw[37], 31, 27);
        uint64_t pva   = qmd_prog_va(q);
        uint32_t gx    = q.dw[32];
        uint32_t gy    = bits(q.dw[33], 15, 0);
        uint32_t gz    = bits(q.dw[34], 15, 0);
        printf("  %-16s QMDv%u.%u type=%u sass=0x%02x | grid=(%u,%u,%u) blk=(%u,%u,%u) | "
               "regs=%u bars=%u smem=%uB free_slots=%2u | VRC=0x%02x (exp 0x%02x) %s | "
               "prog_va=0x%014llx | %p [%s, %zu KiB]\n",
               label, maj, min, qtype, sass, gx, gy, gz, bx, by, bz,
               regs, bars, smem, free_slots, vrc, expected_vrc,
               (vrc == expected_vrc ? "OK" : "MISMATCH!"),
               (unsigned long long)pva, (void*)q.host_va,
               q.vma_path.empty() ? "<anon>" : q.vma_path.c_str(),
               q.vma_size / 1024);
    } else {
        uint32_t vrc = bits(q.dw[38], 7, 0);
        printf("  %-16s QMDv5.0 grid=(%u,%u,%u) VRC=0x%02x (exp 0x%02x) prog_va=0x%014llx [%s]\n",
               label, q.dw[39], bits(q.dw[40], 15, 0), bits(q.dw[41], 15, 0),
               vrc, expected_vrc, (unsigned long long)qmd_prog_va(q),
               q.vma_path.empty() ? "<anon>" : q.vma_path.c_str());
    }
}

static void scan_for_gx_list(const std::vector<uint32_t>& target_gxs,
                             std::map<uint32_t, std::vector<CapturedQmd>>& hits) {
    auto vmas = parse_smaps();
    auto is_target = [&](uint32_t x) {
        return std::find(target_gxs.begin(), target_gxs.end(), x) != target_gxs.end();
    };
    for (const auto& v : vmas) {
        size_t sz = v.end - v.start;
        if (v.perms.size() < 2 || v.perms[0] != 'r' || v.perms[1] != 'w') continue;
        if (sz < 384 || sz > 128ULL * 1024 * 1024) continue;
        if (v.path == "[stack]" || v.path == "[vvar]" || v.path == "[vdso]" || v.path == "[vsyscall]") continue;
        if (v.path.find(".bin") != std::string::npos || v.path.find("qmd_vrc_probe") != std::string::npos) continue;
        bool is_nv = (v.path.find("/dev/nvidia") != std::string::npos);
        bool is_nv_dev = (v.path.find("/dev/nvidia0") != std::string::npos ||
                          v.path.find("/dev/nvidia1") != std::string::npos);
        if (is_nv_dev && (sz == 4096 || sz == 65536)) continue;
        if (!is_nv && v.rss_kb == 0) continue;
        if (!is_nv && v.vmflags.find("io") != std::string::npos) continue;

        const uint32_t* base = reinterpret_cast<const uint32_t*>(v.start);
        size_t n_dw = sz / 4;
        std::vector<uint32_t> buf(std::min<size_t>(n_dw, 16384 + 96));
        size_t pos = 0;
        while (pos + 96 <= n_dw) {
            size_t chunk = std::min<size_t>(16384, n_dw - pos);
            size_t copy_dw = std::min<size_t>(chunk + 95, n_dw - pos);
            if (sigsetjmp(g_jmp, 1) != 0) break;
            g_in_probe = 1;
            std::memcpy(buf.data(), base + pos, copy_dw * 4);
            g_in_probe = 0;

            for (size_t i = 0; i < chunk && (i + 96 <= copy_dw); ++i) {
                const uint32_t* d = buf.data() + i;
                if (d[36] == 0x00010020u &&
                    (d[37] & 0xffu) == 1u &&
                    is_target(d[32]) &&
                    (d[33] & 0xffffu) == 13u &&
                    (d[34] & 0xffffu) == 7u &&
                    (d[18] & 0xffu) == 0x41u &&
                    ((d[0] >> 23) & 0x7u) == 2u) {
                    CapturedQmd q;
                    q.qmd_ver = 401;
                    q.host_va = v.start + (pos + i) * 4;
                    q.vma_path = v.path;
                    q.vma_size = sz;
                    q.gx = d[32];
                    std::memcpy(q.dw.data(), d, 384);
                    hits[q.gx].push_back(q);
                }
                if (d[34] == 0x00010020u &&
                    (d[35] & 0xffu) == 1u &&
                    is_target(d[39]) &&
                    (d[40] & 0xffffu) == 13u &&
                    (d[41] & 0xffffu) == 7u &&
                    ((d[14] >> 16) & 0xffu) == 0x50u &&
                    ((d[4] >> 23) & 0x7u) == 2u) {
                    CapturedQmd q;
                    q.qmd_ver = 500;
                    q.host_va = v.start + (pos + i) * 4;
                    q.vma_path = v.path;
                    q.vma_size = sz;
                    q.gx = d[39];
                    std::memcpy(q.dw.data(), d, 384);
                    hits[q.gx].push_back(q);
                }
            }
            pos += chunk;
        }
    }
}

static const char* qmd41_dw_name(int dw) {
    switch (dw) {
        case 14: return "DEPENDENT_QMD0_POINTER (next graph node QMD ptr)";
        case 32: return "GRID_WIDTH (our tag)";
        case 35: return "FREE_CTA_SLOTS_EMPTY_SM[27:20] / CWD_MEMBAR_TYPE[17:16]";
        case 37: return "VIRTUAL_RESOURCE_COUNT[15:8] | REGISTER_COUNT[24:16] | BARRIER_COUNT[31:27] | CTA_DIM2[7:0]";
        case 38: return "PROGRAM_ADDRESS_LOWER";
        case 39: return "PROGRAM_ADDRESS_UPPER";
        case 42: return "PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED";
        case 43: return "PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED / SIZE / TYPE";
        case 48: return "CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6(0)";
        case 49: return "CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6(0) / SIZE(0)";
        case 58: return "CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6(5)";
        case 59: return "CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6(5) / SIZE(5)";
        default: return "";
    }
}

__global__ void k_read_gpu_va(uint64_t va, uint64_t* out, int n_u64) {
    const uint64_t* src = reinterpret_cast<const uint64_t*>(va);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int i = 0; i < n_u64; ++i) out[i] = src[i];
    }
}

int main() {
    struct sigaction sa{};
    sa.sa_handler = fault_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);

    printf("=== Direct QMDV04_01 + Live GPU-Resident SASS Verification (B200) ===\n");
    CU_CHECK(cuInit(0));
    int drv_ver = 0;
    CU_CHECK(cuDriverGetVersion(&drv_ver));
    CUdevice dev = 0;
    CU_CHECK(cuDeviceGet(&dev, 0));
    char dev_name[128] = {};
    CU_CHECK(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    printf("Device: %s, CUDA driver version: %d\n", dev_name, drv_ver);

    CUcontext ctx = nullptr;
    CU_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU_CHECK(cuCtxSetCurrent(ctx));
    CUstream stream = nullptr;
    CU_CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));

    const size_t kMaxBlocksX = 64;
    const size_t kElems = kMaxBlocksX * 32;
    CUdeviceptr d_a = 0, d_b = 0, d_c = 0, d_out = 0;
    CU_CHECK(cuMemAlloc(&d_a, kElems * sizeof(float)));
    CU_CHECK(cuMemAlloc(&d_b, kElems * sizeof(float)));
    CU_CHECK(cuMemAlloc(&d_c, kElems * sizeof(float)));
    CU_CHECK(cuMemAlloc(&d_out, kMaxBlocksX * sizeof(Rec)));
    CU_CHECK(cuMemsetD8(d_a, 0, kElems * sizeof(float)));
    CU_CHECK(cuMemsetD8(d_b, 0, kElems * sizeof(float)));
    CU_CHECK(cuMemsetD8(d_c, 0, kElems * sizeof(float)));
    CU_CHECK(cuMemsetD8(d_out, 0, kMaxBlocksX * sizeof(Rec)));

    struct Variant {
        const char* name;
        uint8_t vrc;
        uint32_t gx_graph;
        uint32_t gx_direct;
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
    };
    std::vector<Variant> vars = {
        {"VRC_0x00", 0x00, 17, 31},
        {"VRC_0x10", 0x10, 19, 37},
        {"VRC_0x30", 0x30, 23, 41},
        {"VRC_0x31", 0x31, 29, 43},
        {"VRC_0x80", 0x80, 47, 53},
    };

    printf("\n--- [1] Load 5 in-memory 1-byte-patched vec_add cubins (.nv.merc.nv.info @ 0x%zx) ---\n",
           kHeroPatchFileOffset);
    for (auto& v : vars) {
        std::vector<unsigned char> cubin(kCubin_VEC_ADD_0x00,
                                         kCubin_VEC_ADD_0x00 + sizeof(kCubin_VEC_ADD_0x00));
        cubin[kHeroPatchFileOffset] = v.vrc;
        CU_CHECK(cuModuleLoadData(&v.mod, cubin.data()));
        CU_CHECK(cuModuleGetFunction(&v.fn, v.mod, "vec_add"));
        int occ = 0, regs = 0, smem = 0;
        CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, v.fn, 32, 0));
        CU_CHECK(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, v.fn));
        CU_CHECK(cuFuncGetAttribute(&smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, v.fn));
        printf("  %-10s VRC=0x%02x (%3u) | occ_api=%2d | regs=%2d smem=%d\n",
               v.name, v.vrc, v.vrc, occ, regs, smem);
    }

    uint64_t hold_ns = 0;
    void* kargs[] = { &d_a, &d_b, &d_c, &d_out, &hold_ns };

    // [2] Direct cuLaunchKernel: capture immediately after EACH launch before scratch reuse
    printf("\n--- [2] Direct cuLaunchKernel live QMDs (captured immediately per launch) ---\n");
    std::map<std::string, CapturedQmd> direct_nv_qmds;
    for (auto& v : vars) {
        CU_CHECK(cuLaunchKernel(v.fn, v.gx_direct, 13, 7, 32, 1, 1, 0, stream, kargs, nullptr));
        CU_CHECK(cuStreamSynchronize(stream));
        std::map<uint32_t, std::vector<CapturedQmd>> h;
        scan_for_gx_list({v.gx_direct}, h);
        auto it = h.find(v.gx_direct);
        if (it != h.end()) {
            for (size_t k = 0; k < it->second.size(); ++k) {
                std::string lbl = std::string(v.name) + "#" + std::to_string(k);
                print_qmd_summary(lbl.c_str(), v.vrc, it->second[k]);
                if (it->second[k].vma_path.find("/dev/nvidia") != std::string::npos ||
                    direct_nv_qmds.find(v.name) == direct_nv_qmds.end()) {
                    direct_nv_qmds[v.name] = it->second[k];
                }
            }
        } else {
            printf("  %s (gx=%u): NOT FOUND\n", v.name, v.gx_direct);
        }
    }

    // [3] CUDA Graph: 5 measured nodes + 1 trailing sentinel node so all 5 are interior nodes!
    printf("\n--- [3] CUDA Graph live QMDs (all 5 measured nodes are interior nodes) ---\n");
    CUgraph graph = nullptr;
    CU_CHECK(cuGraphCreate(&graph, 0));
    CUgraphNode prev = nullptr;
    for (auto& v : vars) {
        CUDA_KERNEL_NODE_PARAMS kp{};
        kp.func = v.fn;
        kp.gridDimX = v.gx_graph; kp.gridDimY = 13; kp.gridDimZ = 7;
        kp.blockDimX = 32; kp.blockDimY = 1; kp.blockDimZ = 1;
        kp.kernelParams = kargs;
        CUgraphNode node = nullptr;
        CU_CHECK(cuGraphAddKernelNode(&node, graph, prev ? &prev : nullptr, prev ? 1 : 0, &kp));
        prev = node;
    }
    {
        // Trailing sentinel node (gx=59) so VRC_0x80 is also an interior node
        CUDA_KERNEL_NODE_PARAMS kp{};
        kp.func = vars[0].fn;
        kp.gridDimX = 59; kp.gridDimY = 13; kp.gridDimZ = 7;
        kp.blockDimX = 32; kp.blockDimY = 1; kp.blockDimZ = 1;
        kp.kernelParams = kargs;
        CUgraphNode node = nullptr;
        CU_CHECK(cuGraphAddKernelNode(&node, graph, &prev, 1, &kp));
    }
    CUgraphExec gexec = nullptr;
    CU_CHECK(cuGraphInstantiate(&gexec, graph, 0));
    CU_CHECK(cuGraphLaunch(gexec, stream));
    CU_CHECK(cuStreamSynchronize(stream));

    std::vector<uint32_t> graph_gxs;
    for (auto& v : vars) graph_gxs.push_back(v.gx_graph);
    std::map<uint32_t, std::vector<CapturedQmd>> gh;
    scan_for_gx_list(graph_gxs, gh);

    std::map<std::string, CapturedQmd> graph_dma_qmds;
    for (auto& v : vars) {
        auto it = gh.find(v.gx_graph);
        if (it != gh.end()) {
            for (size_t k = 0; k < it->second.size(); ++k) {
                std::string lbl = std::string(v.name) + "#" + std::to_string(k);
                print_qmd_summary(lbl.c_str(), v.vrc, it->second[k]);
                if (it->second[k].vma_path.find("/dev/nvidia") != std::string::npos ||
                    graph_dma_qmds.find(v.name) == graph_dma_qmds.end()) {
                    graph_dma_qmds[v.name] = it->second[k];
                }
            }
        }
    }

    auto diff_pair = [](const char* title, const CapturedQmd& a, const CapturedQmd& b) {
        printf("\n--- [4] Dword diff: %s ---\n", title);
        int nd = 0;
        for (int dw = 0; dw < 96; ++dw) {
            if (a.dw[dw] != b.dw[dw]) {
                nd++;
                printf("  dw[%2d] (+0x%02x): 0x%08x -> 0x%08x  %s\n",
                       dw, dw * 4, a.dw[dw], b.dw[dw], qmd41_dw_name(dw));
            }
        }
        printf("  Total differing dwords: %d / 96\n", nd);
    };
    if (graph_dma_qmds.count("VRC_0x00") && graph_dma_qmds.count("VRC_0x80")) {
        diff_pair("GRAPH VRC_0x00 vs VRC_0x80 (both interior nodes)",
                  graph_dma_qmds["VRC_0x00"], graph_dma_qmds["VRC_0x80"]);
    }
    if (graph_dma_qmds.count("VRC_0x30") && graph_dma_qmds.count("VRC_0x31")) {
        diff_pair("GRAPH VRC_0x30 (48, occ=2) vs VRC_0x31 (49, occ=2) -- knife-edge pair!",
                  graph_dma_qmds["VRC_0x30"], graph_dma_qmds["VRC_0x31"]);
    }
    if (direct_nv_qmds.count("VRC_0x30") && direct_nv_qmds.count("VRC_0x31")) {
        diff_pair("DIRECT cuLaunchKernel VRC_0x30 (48) vs VRC_0x31 (49)",
                  direct_nv_qmds["VRC_0x30"], direct_nv_qmds["VRC_0x31"]);
    }

    // [5] Live GPU-resident finalized SASS bytes for ALL 5 variants via device LDG
    printf("\n--- [5] Live GPU-resident finalized SASS at QMD PROGRAM_ADDRESS (via device LDG) ---\n");
    fflush(stdout);
    uint64_t* d_dump = nullptr;
    if (cudaMalloc(&d_dump, kTextSizeBytes) == cudaSuccess) {
        std::map<std::string, std::vector<uint8_t>> live_code;
        for (const auto& v : vars) {
            auto it = graph_dma_qmds.find(v.name);
            if (it == graph_dma_qmds.end()) continue;
            uint64_t pva = qmd_prog_va(it->second);
            k_read_gpu_va<<<1, 1>>>(pva, d_dump, int(kTextSizeBytes / 8));
            cudaError_t ce = cudaDeviceSynchronize();
            if (ce != cudaSuccess) {
                printf("  LDG(%s @ 0x%014llx) FAILED: %s\n",
                       v.name, (unsigned long long)pva, cudaGetErrorString(ce));
                break;
            }
            std::vector<uint8_t> buf(kTextSizeBytes, 0);
            cudaMemcpy(buf.data(), d_dump, kTextSizeBytes, cudaMemcpyDeviceToHost);
            live_code[v.name] = buf;
            printf("  LDG(%-8s @ 0x%014llx, %zu B) -> OK\n",
                   v.name, (unsigned long long)pva, kTextSizeBytes);
        }
        cudaFree(d_dump);

        const uint8_t* offline_text = kCubin_VEC_ADD_0x00 + kTextFileOffset;
        if (live_code.count("VRC_0x00")) {
            const auto& base = live_code["VRC_0x00"];
            size_t diff_off = 0;
            for (size_t i = 0; i < kTextSizeBytes; ++i)
                if (base[i] != offline_text[i]) diff_off++;
            printf("\n  Live VRC_0x00 vs offline cubin .text.vec_add (%zu B = 56 insns): %zu differing bytes\n",
                   kTextSizeBytes, diff_off);
            for (const auto& v : vars) {
                if (!live_code.count(v.name) || std::string(v.name) == "VRC_0x00") continue;
                size_t diffs = 0;
                for (size_t i = 0; i < kTextSizeBytes; ++i)
                    if (live_code[v.name][i] != base[i]) diffs++;
                printf("  Live VRC_0x00 vs Live %-8s (%zu B = 56 insns): %zu differing bytes\n",
                       v.name, kTextSizeBytes, diffs);
            }
            printf("\n  First 6 live 128-bit SASS instructions in VRAM (VRC_0x00 vs VRC_0x80 vs offline):\n");
            for (int ins = 0; ins < 6; ++ins) {
                uint64_t lo0 = 0, hi0 = 0, lo8 = 0, hi8 = 0, lof = 0, hif = 0;
                std::memcpy(&lo0, base.data() + ins * 16, 8);
                std::memcpy(&hi0, base.data() + ins * 16 + 8, 8);
                if (live_code.count("VRC_0x80")) {
                    std::memcpy(&lo8, live_code["VRC_0x80"].data() + ins * 16, 8);
                    std::memcpy(&hi8, live_code["VRC_0x80"].data() + ins * 16 + 8, 8);
                }
                std::memcpy(&lof, offline_text + ins * 16, 8);
                std::memcpy(&hif, offline_text + ins * 16 + 8, 8);
                printf("    /*%04x*/ live_0x00=%016llx_%016llx | live_0x80=%016llx_%016llx | cubin=%016llx_%016llx\n",
                       ins * 16,
                       (unsigned long long)hi0, (unsigned long long)lo0,
                       (unsigned long long)hi8, (unsigned long long)lo8,
                       (unsigned long long)hif, (unsigned long long)lof);
            }
        }
    }

    fflush(stdout);
    return 0;
}
