// Hero "where does relinquish go?" toggles: all three states from ONE process / GPU / driver.
//
//   At the beginning  = EARLY_RELINQUISH ncols=32, hold 2000 us  (alloc -> relinquish -> 2 ms -> dealloc)
//   Halfway through   = SPLIT_SLEEP      ncols=32, hold 1000 us  (alloc -> 1 ms -> relinquish -> 1 ms -> dealloc)
//   At the end        = LATE_RELINQUISH  ncols=32, hold 2000 us  (alloc -> 2 ms -> relinquish -> dealloc)
//
// Equivalent to running `tcgen05_probe probe 768 2000 3` then `tcgen05_probe probe 768 1000 3`
// in the same process. The probe source is included unchanged.
//
// Build: nvcc -std=c++17 -O3 -gencode arch=compute_100a,code=sm_100a src/hero_toggles.cu -o build/hero_toggles
// Writes probe_grid768W2000 and probe_grid768W1000 to $OUT_DIR (see tcgen05_probe.cu run_dir()).

#define main tcgen05_probe_main
#include "tcgen05_probe.cu"
#undef main

int main() {
    int drv = 0, rt = 0;
    CUDA_CHECK(cudaDriverGetVersion(&drv));
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "# hero_toggles: %s sm_%d%d, %d SMs, cudaDriverVersion=%d, runtime=%d\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount, drv, rt);
    if (prop.major != 10) { fprintf(stderr, "tcgen05 needs sm_10x\n"); return 1; }
    run_probe(768, 2000, 3);   // beginning (EARLY_RELINQUISH) + end (LATE_RELINQUISH)
    run_probe(768, 1000, 3);   // halfway (SPLIT_SLEEP)
    return 0;
}
