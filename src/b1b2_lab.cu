// @name:  b1b2_lab
// @arch:  sm_100a
// @flags: -lcuda
// rev: 2 (2026-12-31) — add uncharged A arms (PDL_PRIM_0x00, no pad) at full grid 16/SM
//   and reduced grid 8/SM on average, at carveout 8 (matched to M) and default; record
//   per-SM A CTA count min/max for every arm.
// rev: 1 (2026-12-31) — same-run, 3-rep confirmation of
//   "dummy-SMEM cap vs VRC cap" under PDL, including the missing VRC cap-8 arm.
//
// Groups (A holds 200 us after triggering; B = uncharged PDL dependent, 4/SM, 20 us body):
//   L  legacy: exact re-run of part2_lab `followup` B1+B2 arms (runtime-compiled
//      k_pdl_prim_smem_pad / k_pdl_dep_u3_128, carveout + dynamic SMEM pad).
//   V  VRC: patched-cubin k_pdl_prim_128 (0x10 cap 8 [NEW], 0x15 cap 6, 0x30 cap 2)
//      + PDL_DEP_0x00, default carveout, 0 B pad (as in part2_lab followup / pdl).
//   M  matched kernel: the SAME k_pdl_prim_128 binary family capped either by a
//      3 KiB dynamic-SMEM pad (PDL_PRIM_0x00) or by the VRC byte (0x10 / 0x30), with
//      identical carveout on A and B. Only the cap mechanism differs.
//      Plus uncharged controls (PDL_PRIM_0x00, no pad): grid 16/SM and grid 8/SM.
// One warm-up round (5 us holds), then 3 measured rounds; arms interleaved within a round.
// Timestamp arithmetic is integer (ns) throughout.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

#include "../build/part2_cubins.h"

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t e_ = (call);                                                  \
        if (e_ != cudaSuccess) {                                                  \
            fprintf(stderr, "CUDA %s:%d %s -> %s\n", __FILE__, __LINE__, #call,   \
                    cudaGetErrorString(e_));                                      \
            fflush(stderr); _exit(2);                                             \
        }                                                                         \
    } while (0)
#define CU_CHECK(call)                                                            \
    do {                                                                          \
        CUresult e_ = (call);                                                     \
        if (e_ != CUDA_SUCCESS) {                                                 \
            const char* n_ = nullptr; cuGetErrorName(e_, &n_);                    \
            fprintf(stderr, "CU %s:%d %s -> %s\n", __FILE__, __LINE__, #call,     \
                    n_ ? n_ : "?");                                               \
            fflush(stderr); _exit(2);                                             \
        }                                                                         \
    } while (0)

struct PdlRec {
    unsigned long long t_pre, t_mid, t_rel, t_exit;
    uint32_t smid, pad;
};

__device__ __forceinline__ unsigned long long now_gt() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}
__device__ __forceinline__ uint32_t get_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

// ---- verbatim from part2_lab.cu:496-537 (legacy group L) ----
__global__ void __launch_bounds__(128, 16)
k_pdl_prim_smem_pad(PdlRec* out, unsigned long long hold_ns) {
    extern __shared__ uint8_t dyn_smem[];
    PdlRec r{};
    r.smid = get_smid();
    if (threadIdx.x == 0) r.t_pre = now_gt();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (threadIdx.x == 0) r.t_mid = now_gt();
    if (hold_ns > 0) {
        if (threadIdx.x == 0) {
            const unsigned long long t0 = now_gt();
            while (now_gt() - t0 < hold_ns) {}
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        r.t_exit = now_gt();
        if (out) out[blockIdx.x] = r;
    }
}

__global__ void __launch_bounds__(128, 16)
k_pdl_dep_u3_128(PdlRec* out, unsigned long long body_ns) {
    PdlRec r{};
    r.smid = get_smid();
    if (threadIdx.x == 0) r.t_pre = now_gt();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) r.t_mid = now_gt();
    if (body_ns > 0) {
        if (threadIdx.x == 0) {
            const unsigned long long t0 = now_gt();
            while (now_gt() - t0 < body_ns) {}
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        r.t_exit = now_gt();
        if (out) out[blockIdx.x] = r;
    }
}

// ---------------------------------------------------------------- metrics (integer ns)
struct Metrics {
    int a_max_live = 0, a_min_per_sm = 0, a_max_per_sm = 0, a_sms = 0;
    int b_cores = 0, b_total = 0, b_max_live_during_A = 0, b_sms_with_overlap = 0;
    long long a_span_ns = 0, a_last_trig_ns = 0, b_first_start_ns = 0;
    long long med_bpre_minus_aend_ns = 0, med_bwait_minus_aend_ns = 0;
    int bad = 0;
};

static long long median_ll(std::vector<long long> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

static Metrics compute(const std::vector<PdlRec>& ha, const std::vector<PdlRec>& hb) {
    Metrics m;
    m.b_total = int(hb.size());
    unsigned long long t0 = ~0ull, a_end = 0, a_lt = 0, b_fs = ~0ull;
    std::map<uint32_t, std::pair<unsigned long long, unsigned long long>> awin;
    std::map<uint32_t, std::vector<std::pair<unsigned long long, int>>> aev;
    std::map<uint32_t, int> a_cnt;
    for (const auto& r : ha) {
        if (r.t_pre == 0 || r.t_exit == 0) { ++m.bad; continue; }
        t0 = std::min(t0, r.t_pre);
        a_end = std::max(a_end, r.t_exit);
        if (r.t_mid) a_lt = std::max(a_lt, r.t_mid);
        auto it = awin.find(r.smid);
        if (it == awin.end()) awin[r.smid] = {r.t_pre, r.t_exit};
        else {
            it->second.first = std::min(it->second.first, r.t_pre);
            it->second.second = std::max(it->second.second, r.t_exit);
        }
        aev[r.smid].push_back({r.t_pre, +1});
        aev[r.smid].push_back({r.t_exit, -1});
        a_cnt[r.smid]++;
    }
    for (auto& [sm, ev] : aev) {
        std::sort(ev.begin(), ev.end());
        int cur = 0;
        for (auto& e : ev) { cur += e.second; m.a_max_live = std::max(m.a_max_live, cur); }
    }
    m.a_sms = int(a_cnt.size());
    m.a_min_per_sm = a_cnt.empty() ? 0 : 1 << 30;
    for (auto& [sm, c] : a_cnt) {
        m.a_min_per_sm = std::min(m.a_min_per_sm, c);
        m.a_max_per_sm = std::max(m.a_max_per_sm, c);
    }

    std::vector<long long> d_pre, d_wait;
    std::map<uint32_t, int> cores_per_sm;
    for (const auto& r : hb) {
        if (r.t_pre == 0 || r.t_exit == 0) { ++m.bad; continue; }
        t0 = std::min(t0, r.t_pre);
        b_fs = std::min(b_fs, r.t_pre);
        auto it = awin.find(r.smid);
        if (it == awin.end()) continue;
        d_pre.push_back((long long)(r.t_pre - it->second.second));
        if (r.t_mid) d_wait.push_back((long long)(r.t_mid - it->second.second));
        if (r.t_pre < it->second.second && it->second.first < r.t_exit) {
            ++m.b_cores;
            cores_per_sm[r.smid]++;
        }
    }
    for (auto& [sm, c] : cores_per_sm) m.b_max_live_during_A = std::max(m.b_max_live_during_A, c);
    m.b_sms_with_overlap = int(cores_per_sm.size());
    m.a_span_ns = (long long)(a_end - t0);
    m.a_last_trig_ns = a_lt ? (long long)(a_lt - t0) : -1;
    m.b_first_start_ns = (long long)(b_fs - t0);
    m.med_bpre_minus_aend_ns = median_ll(d_pre);
    m.med_bwait_minus_aend_ns = median_ll(d_wait);
    return m;
}

// ---------------------------------------------------------------- arms
enum Kind { LEGACY, CUBIN };
struct Arm {
    const char* group;
    const char* name;
    Kind kind;
    const char* idA;  // cubin id (CUBIN) or nullptr
    int carv_a, spad_a, carv_b, bps_a;
};

static const P2Cubin* find_cubin(const char* id) {
    for (const P2Cubin& c : kP2Cubins) if (std::string(c.id) == id) return &c;
    fprintf(stderr, "cubin %s not found\n", id); _exit(3);
}

int main() {
    alarm(240);  // hard watchdog: nothing here should take more than a few seconds
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(0));
    int num_sms = 0, rsv = 0, smem_sm = 0, drv = 0, rt = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&rsv, cudaDevAttrReservedSharedMemoryPerBlock, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
    CUDA_CHECK(cudaDriverGetVersion(&drv));
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    printf("# device: %s  SMs=%d  driverAPI=%d runtime=%d\n", p.name, num_sms, drv, rt);
    printf("# reservedSharedMemoryPerBlock=%d B  maxSharedMemoryPerSM=%d B\n", rsv, smem_sm);

    // cubin kernels
    CUmodule mod[4]; CUfunction fA00, fA10, fA15, fA30, fB00;
    CU_CHECK(cuModuleLoadData(&mod[0], find_cubin("PDL_PRIM_0x00")->data));
    CU_CHECK(cuModuleGetFunction(&fA00, mod[0], "k_pdl_prim_128"));
    CU_CHECK(cuModuleLoadData(&mod[1], find_cubin("PDL_PRIM_0x10")->data));
    CU_CHECK(cuModuleGetFunction(&fA10, mod[1], "k_pdl_prim_128"));
    CUmodule m15, m30, mB;
    CU_CHECK(cuModuleLoadData(&m15, find_cubin("PDL_PRIM_0x15")->data));
    CU_CHECK(cuModuleGetFunction(&fA15, m15, "k_pdl_prim_128"));
    CU_CHECK(cuModuleLoadData(&m30, find_cubin("PDL_PRIM_0x30")->data));
    CU_CHECK(cuModuleGetFunction(&fA30, m30, "k_pdl_prim_128"));
    CU_CHECK(cuModuleLoadData(&mB, find_cubin("PDL_DEP_0x00")->data));
    CU_CHECK(cuModuleGetFunction(&fB00, mB, "k_pdl_dep_128"));
    std::map<std::string, CUfunction> fa = {
        {"PDL_PRIM_0x00", fA00}, {"PDL_PRIM_0x10", fA10}, {"PDL_PRIM_0x15", fA15}, {"PDL_PRIM_0x30", fA30}};

    const Arm arms[] = {
        // L: exact arms of the Dec 13 part2_lab followup run (data/part2/pdl_b1b2_vs_vrc.csv)
        {"L", "B1B2_c0_pad1K_cap4_Bdef",   LEGACY, nullptr, 0, 1024, -1, 4},
        {"L", "B1B2_c0_pad1K_cap4_Bc0",    LEGACY, nullptr, 0, 1024,  0, 4},
        {"L", "B1B2_c0_pad3K_cap2_Bdef",   LEGACY, nullptr, 0, 3072, -1, 2},
        {"L", "B1B2_c0_pad3K_cap2_Bc0",    LEGACY, nullptr, 0, 3072,  0, 2},
        {"L", "B1B2_c4_pad3K_cap4_Bdef",   LEGACY, nullptr, 4, 3072, -1, 4},
        {"L", "B1B2_c4_pad3K_cap4_Bc4",    LEGACY, nullptr, 4, 3072,  4, 4},
        {"L", "B1B2_c8_pad3K_cap8_Bc8",    LEGACY, nullptr, 8, 3072,  8, 8},
        {"L", "B1B2_c29_pad15K_cap6_Bc29", LEGACY, nullptr, 29, 15360, 29, 6},
        {"L", "B1B2_c29_pad15K_cap6_Bdef", LEGACY, nullptr, 29, 15360, -1, 6},
        // V: VRC caps, default carveout, no pad (Dec 13 controls + NEW cap 8)
        {"V", "VRC_v16_cap8_pad0_B00",     CUBIN, "PDL_PRIM_0x10", -1, 0, -1, 8},
        {"V", "VRC_v21_cap6_pad0_B00",     CUBIN, "PDL_PRIM_0x15", -1, 0, -1, 6},
        {"V", "VRC_v48_cap2_pad0_B00",     CUBIN, "PDL_PRIM_0x30", -1, 0, -1, 2},
        // M: same k_pdl_prim_128 binary, cap by pad vs cap by VRC byte, same carveout on A and B
        {"M", "M_SMEM_c8_pad3K_cap8",      CUBIN, "PDL_PRIM_0x00", 8, 3072, 8, 8},
        {"M", "M_VRC_v16_c8_pad0_cap8",    CUBIN, "PDL_PRIM_0x10", 8, 0,    8, 8},
        {"M", "M_SMEM_c0_pad3K_cap2",      CUBIN, "PDL_PRIM_0x00", 0, 3072, 0, 2},
        {"M", "M_VRC_v48_c0_pad0_cap2",    CUBIN, "PDL_PRIM_0x30", 0, 0,    0, 2},
        // M: uncharged controls, same binary family, no pad (rev 2)
        {"M", "M_UNCH_c8_full16",          CUBIN, "PDL_PRIM_0x00", 8, 0,    8, 16},
        {"M", "M_UNCH_c8_half8",           CUBIN, "PDL_PRIM_0x00", 8, 0,    8, 8},
        {"M", "M_UNCH_cdef_full16",        CUBIN, "PDL_PRIM_0x00", -1, 0,  -1, 16},
        {"M", "M_UNCH_cdef_half8",         CUBIN, "PDL_PRIM_0x00", -1, 0,  -1, 8},
    };
    const int n_arms = int(sizeof(arms) / sizeof(arms[0]));

    // occupancy (as configured) for every arm
    printf("# occupancy: arm, occ_A(as launched), occ_B(as launched)\n");
    for (const Arm& a : arms) {
        int oa = -1, ob = -1;
        if (a.kind == LEGACY) {
            CUDA_CHECK(cudaFuncSetAttribute(k_pdl_prim_smem_pad, cudaFuncAttributePreferredSharedMemoryCarveout, a.carv_a));
            CUDA_CHECK(cudaFuncSetAttribute(k_pdl_dep_u3_128, cudaFuncAttributePreferredSharedMemoryCarveout, a.carv_b));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&oa, k_pdl_prim_smem_pad, 128, a.spad_a));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ob, k_pdl_dep_u3_128, 128, 0));
        } else {
            CUfunction f = fa.at(a.idA);
            CU_CHECK(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, a.carv_a));
            CU_CHECK(cuFuncSetAttribute(fB00, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, a.carv_b));
            CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&oa, f, 128, a.spad_a));
            CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&ob, fB00, 128, 0));
        }
        printf("# occ %-28s A=%2d B=%2d\n", a.name, oa, ob);
    }

    const int gb = 4 * num_sms;
    const int ga_max = 16 * num_sms;
    PdlRec *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, ga_max * sizeof(PdlRec)));
    CUDA_CHECK(cudaMalloc(&d_b, gb * sizeof(PdlRec)));
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const unsigned long long hold_a = 200000ull, hold_b = 20000ull;

    printf("CSV,group,arm,rep,carveout_A,s_pad_A,carveout_B,ga,gb,a_max_live,a_min_per_sm,a_max_per_sm,a_sms,"
           "a_span_ns,a_last_trig_ns,b_first_start_ns,b_coresident,b_total,b_max_live_during_A,"
           "b_sms_with_overlap,med_Bpre_minus_Aend_ns,med_Bwait_minus_Aend_ns,bad\n");

    for (int rep = -1; rep < 3; ++rep) {
        const unsigned long long ha_ns = rep < 0 ? 5000ull : hold_a;
        const unsigned long long hb_ns = rep < 0 ? 5000ull : hold_b;
        for (int ai = 0; ai < n_arms; ++ai) {
            const Arm& a = arms[ai];
            const int ga = a.bps_a * num_sms;
            CUDA_CHECK(cudaMemsetAsync(d_a, 0, ga * sizeof(PdlRec), s));
            CUDA_CHECK(cudaMemsetAsync(d_b, 0, gb * sizeof(PdlRec), s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            if (a.kind == LEGACY) {
                CUDA_CHECK(cudaFuncSetAttribute(k_pdl_prim_smem_pad, cudaFuncAttributePreferredSharedMemoryCarveout, a.carv_a));
                CUDA_CHECK(cudaFuncSetAttribute(k_pdl_dep_u3_128, cudaFuncAttributePreferredSharedMemoryCarveout, a.carv_b));
                k_pdl_prim_smem_pad<<<ga, 128, a.spad_a, s>>>(d_a, ha_ns);
                CUDA_CHECK(cudaGetLastError());
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(gb); cfg.blockDim = dim3(128); cfg.stream = s;
                cudaLaunchAttribute at{};
                at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                at.val.programmaticStreamSerializationAllowed = 1;
                cfg.attrs = &at; cfg.numAttrs = 1;
                CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_pdl_dep_u3_128, d_b, hb_ns));
            } else {
                CUfunction f = fa.at(a.idA);
                CU_CHECK(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, a.carv_a));
                CU_CHECK(cuFuncSetAttribute(fB00, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, a.carv_b));
                void* pa = d_a; unsigned long long pre0 = 0, post = ha_ns; int trig = 1;
                void* argsA[] = {&pa, &pre0, &post, &trig};
                CUlaunchConfig ca{};
                ca.gridDimX = ga; ca.gridDimY = 1; ca.gridDimZ = 1;
                ca.blockDimX = 128; ca.blockDimY = 1; ca.blockDimZ = 1;
                ca.sharedMemBytes = a.spad_a; ca.hStream = (CUstream)s;
                CU_CHECK(cuLaunchKernelEx(&ca, f, argsA, nullptr));
                void* pb = d_b; unsigned long long body = hb_ns; int w1 = 1;
                void* argsB[] = {&pb, &body, &w1};
                CUlaunchConfig cb{};
                cb.gridDimX = gb; cb.gridDimY = 1; cb.gridDimZ = 1;
                cb.blockDimX = 128; cb.blockDimY = 1; cb.blockDimZ = 1;
                cb.sharedMemBytes = 0; cb.hStream = (CUstream)s;
                CUlaunchAttribute at{};
                at.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
                at.value.programmaticStreamSerializationAllowed = 1;
                cb.attrs = &at; cb.numAttrs = 1;
                CU_CHECK(cuLaunchKernelEx(&cb, fB00, argsB, nullptr));
            }
            CUDA_CHECK(cudaStreamSynchronize(s));
            if (rep < 0) continue;
            std::vector<PdlRec> ha(ga), hb(gb);
            CUDA_CHECK(cudaMemcpy(ha.data(), d_a, ga * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb.data(), d_b, gb * sizeof(PdlRec), cudaMemcpyDeviceToHost));
            Metrics m = compute(ha, hb);
            printf("CSV,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld,%d,%d,%d,%d,%lld,%lld,%d\n",
                   a.group, a.name, rep, a.carv_a, a.spad_a, a.carv_b, ga, gb,
                   m.a_max_live, m.a_min_per_sm, m.a_max_per_sm, m.a_sms, m.a_span_ns, m.a_last_trig_ns,
                   m.b_first_start_ns, m.b_cores, m.b_total, m.b_max_live_during_A,
                   m.b_sms_with_overlap, m.med_bpre_minus_aend_ns, m.med_bwait_minus_aend_ns, m.bad);
            printf("[%s] %-28s rep=%d A_live=%2d A/SM=[%d..%d] B_cores=%3d/%d (max/SM=%d, SMs=%3d) med(Bpre-Aend)=%+9.3f us bad=%d\n",
                   a.group, a.name, rep, m.a_max_live, m.a_min_per_sm, m.a_max_per_sm, m.b_cores, m.b_total, m.b_max_live_during_A,
                   m.b_sms_with_overlap, m.med_bpre_minus_aend_ns / 1e3, m.bad);
            fflush(stdout);
        }
    }
    printf("# done\n");
    return 0;
}
