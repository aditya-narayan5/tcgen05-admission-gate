#include "prelude.cuh"
template <Mode M, int NCOLS>
__global__ void __launch_bounds__(32)
tmem_probe(Rec* out, unsigned long long hold, int /*unused*/) {
    static_assert(!uses_alloc(M) ||
                  (NCOLS >= 32 && NCOLS <= 512 && (NCOLS & (NCOLS - 1)) == 0),
                  "nCols must be a power of two in [32, 512]");

    __shared__ uint32_t tmem_base;
    const uint32_t slot = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));

    Rec r{};
    r.addr = kNoAddr;
    r.smid = get_smid();
    r.t_pre = now();

    if constexpr (M == EARLY_RELINQUISH) {
        tmem_alloc<NCOLS>(slot);
        r.addr = read_tmem_base(&tmem_base);   r.t_alloc = now();
        tmem_relinquish();                     r.t_rel   = now();
        hold_ns(hold);
        tmem_dealloc<NCOLS>(r.addr);           r.t_del   = now();
    } else if constexpr (M == LATE_RELINQUISH) {
        tmem_alloc<NCOLS>(slot);
        r.addr = read_tmem_base(&tmem_base);   r.t_alloc = now();
        hold_ns(hold);
        tmem_relinquish();                     r.t_rel   = now();
        tmem_dealloc<NCOLS>(r.addr);           r.t_del   = now();
    } else if constexpr (M == NO_TCGEN05) {
        hold_ns(hold);
    } else if constexpr (M == PERMIT_ONLY) {
        tmem_alloc<NCOLS>(slot);
        r.addr = read_tmem_base(&tmem_base);   r.t_alloc = now();
        tmem_dealloc<NCOLS>(r.addr);           r.t_del   = now();
        hold_ns(hold);
        tmem_relinquish();                     r.t_rel   = now();
    } else if constexpr (M == RELINQUISH_ONLY) {
        tmem_relinquish();                     r.t_rel   = now();
        hold_ns(hold);
    } else if constexpr (M == SPLIT_SLEEP) {
        tmem_alloc<NCOLS>(slot);
        r.addr = read_tmem_base(&tmem_base);   r.t_alloc = now();
        hold_ns(hold);
        tmem_relinquish();                     r.t_rel   = now();
        hold_ns(hold);
        tmem_dealloc<NCOLS>(r.addr);           r.t_del   = now();
    }

    r.t_exit = now();
    if (out && threadIdx.x == 0) out[blockIdx.x] = r;
}
template __global__ void tmem_probe<RELINQUISH_ONLY,0>(Rec*,unsigned long long,int);
