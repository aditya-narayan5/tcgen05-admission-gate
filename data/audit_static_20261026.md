# tcgen05 / TMEM static audit — 2026-10-26 (CPU-only)

**Prebuilt-binary pass** (2026-10-26): torch 2.13.0+cu130, vllm 0.32.0, sglang 0.5.21 / sglang-kernel 0.4.7,
flashinfer 0.7.0.post1 (+ jit-cache sm100a), nvidia-cutlass-dsl 4.8.0. Harvest: **583 sm_10x cubins** containing
`tcgen05` SASS → **2,599 kernel instances** (2,257 unique mangled names; 2,440 sm_100/100a + 159 sm_103/103a).
Raw rows: `data/audit/static_prebuilt_20261026_all.csv.gz`. Every row has `n_alloc > 0` (inclusion criterion), and all
2,599 carry `EIATTR_VRC_CTA_INIT_COUNT = 0x80`.

**JIT pass** (2026-10-26, separate): DeepGEMM 5081f85 kernels compiled on a B200 plus cuBLAS `nvjet`
kernels it pulled in. Only the flagged rows were kept: `data/audit/jit_deepgemm_cublas_20261026_flagged.csv`
(117 rows, all `NO_RELINQUISH`, all VRC 0x80). This pass is **not** part of the 2,599 count.

| flag | kernels | meaning |
|---|---|---|
| (clean) | 248 | alloc → relinquish before any MMA (or no alloc) |
| MMA_BEFORE_RELINQUISH=n | 2224 | relinquish exists but sits after n MMA sites in address order (heuristic; n=4 for 1823 of them) |
| NO_RELINQUISH(held_until_exit) | 127 | alloc + dealloc present, **no `UVIRTCOUNT.DEALLOC` anywhere in the cubin** (verified with whole-cubin cuobjdump, all functions) |

## NO_RELINQUISH — the finding

All 127 kernels never execute `tcgen05.relinquish_alloc_permit`; the permit is held until CTA exit.

| package / .so | kernel family | cta | ncols | kernels |
|---|---|---|---|---|
| sglang-kernel `flashmla_ops.abi3.so` | `cutlass::fmha::kernel::Sm100FmhaFwdKernelTmaWarpspecialized`, `Sm100FmhaBwdKernelTmaWarpSpecialized`, `Sm100FmhaBwdMlaKernel…` (sm_100 + sm_103a) | 1 | 512 | 44 |
| vllm `_flashmla_C.abi3.so` | `Sm100FmhaFwdKernelTmaWarpspecialized` | 1 | 512 | 14 |
| vllm `_C_stable_libtorch.abi3.so` | `Sm100FmhaMlaKernelTmaWarpspecialized` | 2 | 512 | 12 |
| vllm `_C_stable_libtorch.abi3.so` | **`sm100::fwd_prod_v2::attn_res_fwd_online_v2_kernel<…>`** (vllm-native, not CUTLASS) | 1 | **256** | 27 |
| flashinfer `fmha_cutlass_sm100a.so` | `Sm100FmhaFwdKernelTmaWarpspecialized` | 1 | 512 | 24 |
| flashinfer `mla.so` | `Sm100FmhaMlaKernelTmaWarpspecialized` | 2 | 512 | 6 |

Interpretation:
- The CUTLASS **GEMM** library kernels (GemmUniversal: fused_moe, gemm_sm100, fp4/fp8/mxfp8, libtorch) all relinquish
  (after the MMA loop, see below), so "CUTLASS is fine" holds for the library — but the CUTLASS **FMHA example kernels**
  (`examples/77_blackwell_fmha`, vendored by vllm, sglang-kernel and flashinfer) do not relinquish at all.
- 512-column allocators: a co-resident CTA could not allocate anyway until dealloc, so the missing relinquish mostly costs
  the prologue overlap of the next CTA / next PDL kernel (report §2).
- **The 256-column vLLM Kimi K3 `attn_res_fwd_online_v2_kernel` is deliberate.** Source (vllm v0.32.0
  `csrc/kimi_k3/attn_res_kernel.cu`): template parameter `bool RELEASE_TMEM = false` (l.233, 883),
  `if constexpr (RELEASE_TMEM) tmem_release_allocation_lock();` right after the alloc (l.311), and the host launches
  `grid = RELEASE_TMEM ? num_sm * 2 : num_sm` (l.908). The shipped instantiations use the 1-CTA/SM persistent
  configuration, where holding the permit costs nothing; the relinquish path exists for the 2-CTA/SM configuration.

## MMA_BEFORE_RELINQUISH

Value distribution: 2 ×106, 4 ×1823, 6 ×2, 8 ×256, 12 ×1, 16 ×36 (largest: cutlass/cutlass_mslk GemmUniversal in
libtorch_cuda / gemm_sm100, and flashinfer `DeviceGemmMxfp8` in mxfp8_gemm_cutlass.so — all 512 columns, persistent).
Per report §2 this is expected for full-TMEM persistent GEMMs; treat as "inspect manually", not a defect.

## JIT pass: DeepGEMM + cuBLAS (separate run, flagged rows only)

| family | cta | ncols | kernels |
|---|---|---|---|
| DeepGEMM `sm100_mqa_logits` / `sm100_paged_mqa_logits` | 1 | 512 | 61 |
| DeepGEMM `sm100_bf16_mega_gate_impl` | 1 | 512 | 17 |
| DeepGEMM `sm100_mega_mhc_impl` / `sm100_tf32_hc_prenorm_gemm_impl` | 1 | 256 | 8 |
| DeepGEMM `sm100_fp8_fp4_gemm_1d1d_impl` / `sm100_bf16_gemm_impl` / `sm100_bmn_bnk_mn_gemm_impl` | 1 | 32–128 | 9 |
| cuBLAS `nvjet_sm100_*` (incl. 8 `2cta` variants) | 1 / 2 | — | 22 |

None of these relinquish. For DeepGEMM this is source-confirmed intent: `sm100_bf16_gemm.cuh:357` (and three other
impls) — *"we also forbid two CTAs to share the same SM and its tensor memory"*. The dominant production pattern is
therefore persistent, deliberately 1-CTA/SM kernels; relinquish-early matters for small-tile, multi-CTA/SM kernels and
for PDL overlap (blog §5).

## Caveats / to verify on GPU
- `ncols` is read from the `UMOV` immediate feeding `FIND_AND_SET` (granule = 32 columns); CUTLASS variants that compute
  the count leave it blank (none observed in this run).
- Each source alloc shows as 2 `FIND_AND_SET` sites (retry spin) → `n_alloc` is even by construction.
- The prebuilt pass covers prebuilt cubins only; JIT-compiled kernels (Triton, CuTe DSL, flashinfer JIT) are not covered
  except the DeepGEMM/cuBLAS pass above.
- `vrc` here was read from `.nv.info` (what `cuobjdump -elf` prints). For unmodified nvcc output it always equals the
  `.nv.merc.nv.info` copy the driver honours; `tools/tmem_audit.py` now reports both (`vrc`, `vrc_merc`).
