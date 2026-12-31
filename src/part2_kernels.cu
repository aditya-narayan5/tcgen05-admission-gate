// part2_kernels.cu — Standalone sm_100a cubin target for Part 2 Lab:
//   1. clock64() + globaltimer cadence probes (plain + relinquish-only, VRC-patched)
//   2. 128-thread PDL primary & dependent kernels (VRC-patched for exact CTA caps,
//      PDL starvation breaking, complementary VRC charges, and A=48/49+B=32 knife-edge)
//
// Safety invariant: zero tcgen05.alloc / tcgen05.dealloc instructions exist in this file.

#include <cstdint>

constexpr uint32_t kNoAddr = 0xFFFFFFFFu;

struct ClkRec {
    unsigned long long gt_pre, gt_alloc, gt_rel, gt_exit;
    unsigned long long clk_pre, clk_alloc, clk_rel, clk_exit;
    uint32_t smid, addr;
};

struct PdlRec {
    unsigned long long t_pre, t_mid, t_rel, t_exit;
    uint32_t smid, pad;
};

__device__ __forceinline__ unsigned long long now_gt() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ unsigned long long now_clk() {
    unsigned long long c;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory");
    return c;
}

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

__device__ __forceinline__ void spin_gt(unsigned long long ns) {
    if (ns == 0) return;
    const unsigned long long t0 = now_gt();
    while (now_gt() - t0 < ns) {}
    __syncwarp();
}

__device__ __forceinline__ void tmem_relinquish_1cta() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

// 1. Plain 1-warp cadence + exact-CTA pool probe (zero tcgen05, VRC=0x00 by default)
extern "C" __global__ void __launch_bounds__(32)
k_cad_plain_clk(ClkRec* out, unsigned long long hold_ns, int /*arm*/) {
    ClkRec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.gt_pre  = now_gt();
    r.clk_pre = now_clk();
    spin_gt(hold_ns);
    r.clk_exit = now_clk();
    r.gt_exit  = now_gt();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// 2. Relinquish-only 1-warp cadence probe (no alloc/dealloc, VRC=0x00 -> patched to 0x80)
extern "C" __global__ void __launch_bounds__(32)
k_cad_relonly_clk(ClkRec* out, unsigned long long hold_ns, int /*arm*/) {
    ClkRec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.gt_pre  = now_gt();
    r.clk_pre = now_clk();
    tmem_relinquish_1cta();
    r.clk_rel = now_clk();
    r.gt_rel  = now_gt();
    spin_gt(hold_ns);
    r.clk_exit = now_clk();
    r.gt_exit  = now_gt();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// 3. 128-thread (4-warp) PDL primary kernel: natural occupancy = 16 CTAs/SM (64 warps = 100% full)
extern "C" __global__ void __launch_bounds__(128, 16)
k_pdl_prim_128(PdlRec* out, unsigned long long pre_ns, unsigned long long post_ns, int do_trigger) {
    PdlRec r{};
    r.smid = get_smid();
    if (threadIdx.x == 0) r.t_pre = now_gt();
    if (pre_ns > 0) {
        if (threadIdx.x == 0) {
            const unsigned long long t0 = now_gt();
            while (now_gt() - t0 < pre_ns) {}
        }
        __syncthreads();
    }
    if (do_trigger) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        if (threadIdx.x == 0) r.t_mid = now_gt();
    }
    if (post_ns > 0) {
        if (threadIdx.x == 0) {
            const unsigned long long t0 = now_gt();
            while (now_gt() - t0 < post_ns) {}
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        r.t_exit = now_gt();
        if (out) out[blockIdx.x] = r;
    }
}

// 4. 128-thread (4-warp) PDL dependent kernel: natural occupancy = 16 CTAs/SM
extern "C" __global__ void __launch_bounds__(128, 16)
k_pdl_dep_128(PdlRec* out, unsigned long long body_ns, int do_wait) {
    PdlRec r{};
    r.smid = get_smid();
    if (threadIdx.x == 0) r.t_pre = now_gt();
    if (do_wait) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        __syncthreads();
        if (threadIdx.x == 0) r.t_mid = now_gt();
    }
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
