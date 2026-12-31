# Data

Raw output of the B200 runs the post reports, as written by the programs in `src/`, plus the static audit. Every
number in the post is recomputed from these files by `analysis/verify_numbers.py`. See
[REPRODUCE.md](../REPRODUCE.md) for which file backs which claim.

All GPU runs: NVIDIA B200 (`sm_100a`, 148 SMs, 512 tensor-memory columns per SM), CUDA 13.1 (`nvcc 13.1` in October; `nvcc 13.1.115` in December), one GPU per run, rented by the minute. Three driver versions were used: 580.95.05, 620.70.06 and 620.70.10.
Occupancy, residency and overlap results were identical on all three. Sub-microsecond admission latencies differ
slightly between drivers and between GPUs.

## Conventions

- **Per-CTA traces** (`probe_grid*.csv`, `*_ctas.csv.gz`, `*_trace*.csv`) have one row per CTA per repetition.
  `t_pre`, `t_alloc`, `t_rel`, `t_del` and `t_exit` are `%globaltimer` readings in ns, relative to the earliest
  CTA of that launch. They mark CTA entry, the allocator returning, relinquish, dealloc and exit. `-1` means the
  CTA did not execute that step. `smid` is `%smid`. `addr` is the tensor-memory address the allocator returned.
- **Summaries** (`*_summary.csv`, `*_results.csv`) are computed by the same program from its own trace, in the
  same process. Spans are in µs, from the earliest CTA entry to the latest CTA exit.
- **`stdout.log`** is the program's complete console output, including its occupancy queries and per-stage
  summaries. Several checks read these logs directly.
- **`environment.json`** in a dated folder records date, GPU, driver, nvcc, program and arguments.
- **`.csv.gz`** files are gzipped CSV. `zcat`, `pandas.read_csv` and `analysis/_paths.py:rows()` all read them.
- `fast`/`slow` and `die` columns name the two SM groups that admit CTAs at different rates (§3). The
  assignment is per GPU.

## Datasets

### October 2026: the first observations (§1, §2, §4)

| File | Driver | Program | What it is |
|---|---|---|---|
| `probe_grid768W1000.csv` | 580.95.05 | `tcgen05_probe probe 768 1000 3` | Probes A–F at 768 CTAs: the all-zero addresses |
| `xf4_concurrent.log` | 580.95.05 | `tcgen05_probe xf` | Two kernels, two streams: experiments X0–X4 |
| `isolate_summary.txt`, `isolate_eiattr.csv` | 580.95.05 | `tcgen05_probe isolate 768 1000 3` | The dead-code isolation matrix and per-kernel attributes |
| `audit_static_20261026.md`, `audit/` | CPU only | `tools/tmem_audit.py` | Static audit of prebuilt `sm_10x` libraries, and of DeepGEMM/cuBLAS JIT kernels |

These runs were built from an earlier development version of `tcgen05_probe.cu`. The December 13 reruns of
`isolate`, `xf` and `probe 4736` from the committed source (`followup_20261213/`) reproduce them.

### December 8–12: patching the byte (§0, §2, §3)

| File | Driver | Program | What it is |
|---|---|---|---|
| `patch_results.csv` | 620.70.06 | `b200_verify patch` | Patch matrix P0–P4e: which copy of the byte, which kernel |
| `cta2_results.csv`, `cta2_cross_results.csv` | 620.70.06 | `b200_verify all` | `cta_group::2` and 1-CTA/2-CTA pool sharing (X5–X7) |
| `hol_control.csv` | 620.70.06 | `b200_verify all` | Head-of-line and stream-priority control |
| `perf_cliff_summary.csv`, `perf_cliff_ctas_14_15_16.csv` | 620.70.06 | `b200_verify all` | The capacity cliff at 8, 12, 14, 15, 16 and 24 CTAs/SM, with per-CTA traces at 14–16 |
| `probe_grid1480W1000.csv` | 620.70.10 | `tcgen05_probe probe 1480 1000 3` | Probes A–F at 1,480 CTAs (10/SM) |
| `hero_vec_add_summary.csv`, `hero_vec_add_grid1480W1000.csv`, `hero.json` | 620.70.10 | `hero_vec_add_bench 10 1000 3` | vec_add with the Mercury byte at 0x00 and 0x80 |
| `patch_trace_summary.csv`, `patch_trace_grid1480W1000.csv`, `hero_dormant.json` | 620.70.10 | `b200_verify patch_trace` | Per-CTA traces of the four key patch cases |

### December 13: follow-ups and confirmation reruns (§1–§5)

| Folder / file | Driver | Program | What it is |
|---|---|---|---|
| `part2/pool_*.csv`, `part2/pdl_results.csv`, `part2/cadence_procs_gpuA_70_78.csv` | 620.70.10 | `part2_lab all` | Pool = 128 knife-edge, PDL × VRC, admission cadence (GPU A: 70/78) |
| `part2/cadence_*.csv`, `part2/u3_*.csv` | 620.70.10 | `part2_lab cad_u3` | Cadence and die ping (GPU B: 74/74), shared-memory carveout (Epilogue sidenote [2]) |
| `part2/die_ping_sym_gpuC.csv`, `part2/pdl_b1b2_vs_vrc.csv`, `part2/u3_quirk_trace.csv` | 620.70.10 | `part2_lab followup` | Symmetric 2×2 die ping (GPU C), first dummy-SMEM vs VRC comparison |
| `followup_20261213/followup_caps.csv`, `followup_vecadd_nohold.csv` | 620.70.10 | `followup_lab caps`, `vecadd` | Live caps at VRC 0x04–0x09, reverse patch, vec_add without a hold |
| `followup_20261213/followup_sass_*` | 620.70.10 | `followup_lab sass` | Auxiliary `cuda-gdb` and `ncu` disassembly dumps (note: `cuda-gdb` stops after pre-entry driver fragments; see `qmd_20261227/` for the primary raw VRAM `LDG` verification on `vec_add`) |
| `followup_20261213/isolate_*`, `xf_stdout.log`, `probe_grid4736W1000*` | 620.70.10 | `tcgen05_probe isolate / xf / probe 4736` | Reruns from the committed source, and the 4,736-CTA run (32/SM) |
| `cliff_lab_20261213/` | 620.70.10 | `cliff_lab cliff` | Two-anchor die map and the capacity cliff, in one process |
| `cliff_lab_20261213/first_run/` | 620.70.10 | `cliff_lab all` (first version) | vec_add CTA shapes (§3 "What If the CTAs Did Some Work?"); its die map was superseded by the run above |
| `timing_confirm_20261213/` | 620.70.10, 620.70.06 | `b200_verify all`, `part2_lab pool` / `pdl`, `tcgen05_probe xf`, `timing_audit` | Reruns of every stage that reports a gap, after the arithmetic fix below |

### December 27–31: the final experiments (§0, §2, §3, Epilogue)

| Folder | Driver | Program | What it is |
|---|---|---|---|
| `qmd_20261227/` | 620.70.10 | `qmd_vrc_probe` | Live `QMDV04_01` descriptor words (word 37 `VIRTUAL_RESOURCE_COUNT`, word 35 `FREE_CTA_SLOTS_EMPTY_SM`, word 18 `SHARED_MEMORY_SIZE`) and bit-for-bit live VRAM SASS read via device `LDG` at `PROGRAM_ADDRESS` |
| `hero_toggles_20261228/` | 620.70.10 | `hero_toggles` | Early, split and late relinquish at 768 CTAs, matched holds (§1) |
| `vrc_sweep_20261228/` | 620.70.10 | `vrc_sweep` | Every VRC value 0x00–0x80 on one kernel: the dial |
| `cta2x_20261229/` | 620.70.10 | `b200_verify cta2x` | `cta_group::2` in both directions, X5–X11 (half a pair) |
| `sdepth_20261230/`, `hold_20261230/` | 620.70.10 | `sdepth_lab sdepth`, `sdepth_lab hold` | Final-refill depth; spinning vs sleeping holds |
| `admit_20261231/` (+ `gsctl/`) | 620.70.10 | `admit_lab all`, `admit_lab gsctl` | Admission interval vs CTA size and warps relinquishing; the final vec_add table |
| `b1b2_20261231/` | 620.70.10 | `b1b2_lab` | Dummy shared memory vs a VRC cap under PDL (rev1, then rev2 with uncharged arms) |
| `section2/` | — (CPU, nvcc 13.1.115) | `cuobjdump`, `tools/eidiff.py` | ELF and SASS listings for §2; `make isolation` regenerates and compares them |

## Timing: how it was measured, and one bug that was fixed

Kernels read `%globaltimer` with one 64-bit instruction. PTX documents only that it is "a 64-bit global
nanosecond timer". On these B200s it counts from the Unix epoch (about 1.8 × 10¹⁸ ns), ticks in 32 ns steps, and
never went backwards on any of the 148 SMs. A cross-SM ping-pong found offsets consistent with zero, bounded to
about ±0.4 µs (`src/timing_audit.cu`). So intervals between two timestamps **on the same SM** are exact to the
32 ns tick. Gaps **between SMs** carry the tick error plus up to about ±0.4 µs of possible offset.

**The bug.** At 1.8 × 10¹⁸, adjacent `double` values are 256 ns apart. Some gap columns were originally computed
as `double(t1) - double(t2)`, which gives up to ±0.256 µs of error. The affected columns:

- `med_start_minus_Aend_us` (X0–X7)
- `b_minus_a_last_dispatch_us` (head-of-line)
- `max_alloc_wait_us` (perf cliff)
- `med_Bpre_minus_Aend_us` (knife-edge)
- the PDL `b_minus_alast_*` / `med_B*_minus_Aend_us` columns

The sources in `src/` now subtract as integers first. `timing_confirm_20261213/` reran every affected stage with
the fixed sources, and every count and every occupancy cap reproduced exactly. The original CSVs are kept unchanged
as the record of the original runs. Where the post quotes a sub-microsecond gap, `verify_numbers.py` recomputes it
from the integer per-CTA timestamps, or reads it from the confirmation rerun.

## Sources as run vs sources in `src/`

The programs in `src/` are the latest versions. Some datasets were recorded by an earlier version of the same
program. Later versions added modes and fixed the timing arithmetic above, without changing the measurement in
any mode that already existed. These datasets were recorded with exactly the committed source:

- `hero_vec_add_bench`
- `followup_lab sass`
- `timing_audit`
- `tcgen05_probe xf` (December 13)
- `b200_verify cta2x`
- the `part2_lab pool` and `pdl` confirmation reruns
- `cliff_lab cliff`
- `hero_toggles`
- `vrc_sweep`
- `sdepth_lab hold`
- `admit_lab gsctl`
- `b1b2_lab` rev 2

Rebuilding the five patched-cubin headers (`make cubins`) with nvcc 13.1.115 gives files byte-identical to the
ones those runs loaded.

## What was changed for publication

The files are as the programs wrote them, with three exceptions:

1. The internal job runner's run identifiers were removed from file names, CSV columns and log headers. Its
   container paths were replaced by `$OUT_DIR`, and each run manifest was reduced to the `environment.json` fields
   above. In the two October logs, the runner's compile lines were replaced by a one-line `# program:` comment.
2. A few files were renamed to match:
   - `b1b2_*_rev1` / `_rev2` are the two `b1b2_lab` revisions.
   - `cliff_lab_20261213/first_run/` is the first `cliff_lab` run.
   - `admit_20261231/gsctl/` is the `gsctl` mode.
3. Some large per-CTA traces are stored gzipped. `followup_20261213/probe_grid4736W1000.csv.gz` (340,992 rows:
   4,736 CTAs × 24 variant/column combinations × 3 reps) comes from the same run as its `_stdout.log`.
