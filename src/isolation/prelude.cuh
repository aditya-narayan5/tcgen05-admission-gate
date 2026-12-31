#include <vector>
#include <algorithm>
#include <map>
#include <string>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <chrono>
#include <array>


#include <climits>
#include <cstdarg>
#include <cstring>


#define CUDA_CHECK(call)                                                \
do {                                                                    \
    cudaError_t err_ = (call);                                          \
    if (err_ != cudaSuccess) {                                          \
        fprintf(stderr, "CUDA Error at %s:%d: %s -> %s\n",              \
                __FILE__, __LINE__, #call, cudaGetErrorString(err_));   \
        std::abort();                                                   \
    }                                                                   \
} while (0)


enum Mode : int {
    EARLY_RELINQUISH = 0, // alloc -> relinquish -> sleep -> dealloc
    LATE_RELINQUISH  = 1, // alloc -> sleep -> relinquish -> dealloc
    NO_TCGEN05       = 2, // no tcgen05 instructions in this instantiation at all
    PERMIT_ONLY      = 3, // alloc -> dealloc -> sleep -> relinquish (holds permit, 0 columns)
    RELINQUISH_ONLY  = 4, // relinquish -> sleep (no alloc)
    SPLIT_SLEEP      = 5, // alloc -> sleep -> relinquish -> sleep -> dealloc
};

__host__ __device__ constexpr bool uses_alloc(Mode m) {
    return m == EARLY_RELINQUISH || m == LATE_RELINQUISH ||
           m == PERMIT_ONLY      || m == SPLIT_SLEEP;
}


constexpr uint32_t kNoAddr = 0xFFFFFFFFu;

// Raw globaltimer values; 0 == "event did not happen in this mode".
struct Rec {
    unsigned long long t_pre, t_alloc, t_del, t_rel, t_exit;
    uint32_t smid, addr;
};

// ---------------------------------------------------------------- device helpers

__device__ __forceinline__ unsigned long long now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ void spin_ns(unsigned long long ns) {
    const unsigned long long t0 = now();
    while (now() - t0 < ns) { }
    __syncwarp();
}

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

// Deadline-based hold; reconverge before any .sync.aligned instruction.
__device__ __forceinline__ void hold_ns(unsigned long long ns) {
    const unsigned long long t0 = now();
    while (now() - t0 < ns) __nanosleep(256);
    __syncwarp();
}

template <int NCOLS>
__device__ __forceinline__ void tmem_alloc(uint32_t smem_slot) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_slot), "r"(NCOLS) : "memory");
}

template <int NCOLS>
__device__ __forceinline__ void tmem_dealloc(uint32_t taddr) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(taddr), "r"(NCOLS) : "memory");
}

__device__ __forceinline__ void tmem_relinquish() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

// Make the address written by tcgen05.alloc visible to all threads.
__device__ __forceinline__ uint32_t read_tmem_base(const uint32_t* slot) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    return *slot;
}

// ---------------------------------------------------------------- kernels
// Launch with exactly one warp (blockDim = 32): alloc/dealloc/relinquish are
