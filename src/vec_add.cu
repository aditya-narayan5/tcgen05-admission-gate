// vec_add.cu — Minimal, presentation-friendly vector addition with a 1 ms CTA hold
// and per-CTA timing log, compiled for Blackwell (sm_100a).
//
// Compile locally:
//   nvcc -std=c++17 -O3 -gencode arch=compute_100a,code=sm_100a -cubin -o vec_add.cubin src/vec_add.cu
//
// Contains zero tcgen05 instructions; compiler emits EIATTR_VRC_CTA_INIT_COUNT = 0x00.

#include <cstdint>

struct Rec {
    uint64_t t_pre;
    uint64_t t_exit;
    uint32_t smid;
};

__device__ __forceinline__ uint64_t now() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ uint32_t smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

extern "C" __global__ void
__launch_bounds__(32)
vec_add(const float* a, const float* b,
        float* c, Rec* out, uint64_t ns) {
    int cta = blockIdx.x;
    int i = cta * 32 + threadIdx.x;
    uint64_t t0 = now();
    c[i] = a[i] + b[i];
    while (now() - t0 < ns)
        __nanosleep(256);
    if (!threadIdx.x)
        out[cta] = {t0, now(), smid()};
}
