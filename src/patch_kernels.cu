// patch_kernels.cu — Standalone sm_100a kernels for causal EIATTR_VRC_CTA_INIT_COUNT patching.
// Compile locally:
//   nvcc -std=c++17 -O3 -gencode arch=compute_100a,code=sm_100a -cubin -o patch_kernels.cubin src/patch_kernels.cu
//
// Safety invariant: every kernel launched under patched metadata NEVER executes
// tcgen05.alloc or tcgen05.dealloc (host always passes arm = 0).

#include <cstdint>

constexpr uint32_t kNoAddr = 0xFFFFFFFFu;

struct Rec {
    unsigned long long t_pre, t_alloc, t_del, t_rel, t_exit;
    uint32_t smid, addr;
};

__device__ __forceinline__ unsigned long long now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

__device__ __forceinline__ void hold_ns(unsigned long long ns) {
    const unsigned long long t0 = now();
    while (now() - t0 < ns) __nanosleep(256);
    __syncwarp();
}

__device__ __forceinline__ void tmem_alloc_32(uint32_t smem_slot) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;"
                 :: "r"(smem_slot) : "memory");
}

__device__ __forceinline__ void tmem_dealloc_32(uint32_t taddr) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;"
                 :: "r"(taddr) : "memory");
}

__device__ __forceinline__ void tmem_relinquish() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t read_tmem_base(const uint32_t* slot) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    return *slot;
}

// 1. Plain kernel: zero tcgen05 instructions anywhere (compiler emits VRC = 0x0).
extern "C" __global__ void __launch_bounds__(32)
k_plain(Rec* out, unsigned long long hold, int /*arm*/) {
    Rec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.t_pre = now();
    hold_ns(hold);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// 2. Dormant kernel: tcgen05.alloc/dealloc/relinquish in binary behind runtime-false branch (VRC = 0x80).
extern "C" __global__ void __launch_bounds__(32)
k_dormant(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.t_pre = now();
    if (arm) {
        tmem_alloc_32(slot);
        r.addr = read_tmem_base(&tmem_base); r.t_alloc = now();
        tmem_relinquish();                   r.t_rel   = now();
        tmem_dealloc_32(r.addr);             r.t_del   = now();
    }
    hold_ns(hold);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}

// 3. Relinquish-only kernel: executes relinquish, contains no alloc/dealloc (VRC = 0x0).
extern "C" __global__ void __launch_bounds__(32)
k_relinquish_only(Rec* out, unsigned long long hold, int /*arm*/) {
    Rec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.t_pre = now();
    tmem_relinquish(); r.t_rel = now();
    hold_ns(hold);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}
