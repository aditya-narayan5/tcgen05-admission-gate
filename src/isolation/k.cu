// k.cu: three single-kernel cubins for §2's process of elimination, one per macro:
//   -DK_PLAIN        no tcgen05 instruction
//   -DK_DORMANT      alloc, relinquish and dealloc inside a branch that is never taken (arm = 0)
//   -DK_DORMANT_REL  the dormant kernel with a relinquish on the path that runs
// Build and compare: scripts/isolation_check.sh (make isolation). real_plain.cu and relonly.cu are
// tcgen05_probe's own NO_TCGEN05 and RELINQUISH_ONLY instantiations, rebuilt alone.
#include "prelude.cuh"
#if defined(K_PLAIN)
__global__ void __launch_bounds__(32)
tmem_probe_plain(Rec* out, unsigned long long hold, int /*unused*/) {
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    hold_ns(hold);
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}
#elif defined(K_DORMANT)
__global__ void __launch_bounds__(32)
tmem_probe_dormant(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));

    Rec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.t_pre = now();

    if (arm) {
        tmem_alloc<32>(slot);
        r.addr = read_tmem_base(&tmem_base);   r.t_alloc = now();
        tmem_relinquish();                     r.t_rel   = now();
        tmem_dealloc<32>(r.addr);              r.t_del   = now();
    }
    hold_ns(hold);

    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}
#elif defined(K_DORMANT_REL)
__global__ void __launch_bounds__(32)
tmem_probe_dormant_rel(Rec* out, unsigned long long hold, int arm) {
    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
    Rec r{}; r.addr = kNoAddr; r.smid = get_smid(); r.t_pre = now();
    if (arm) { tmem_alloc<32>(slot); r.addr = read_tmem_base(&tmem_base); r.t_alloc = now(); }
    tmem_relinquish();                         r.t_rel = now();
    hold_ns(hold);
    if (arm) { tmem_dealloc<32>(r.addr);       r.t_del = now(); }
    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}
#endif
