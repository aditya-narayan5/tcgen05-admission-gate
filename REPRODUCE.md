# Reproducing the post, section by section

Companion guide for **[One metadata byte makes `vec_add` 10× slower](https://inferhaus.com/writing/tcgen05-admission-gate)**. Each claim in the post can be checked at three levels:

1. **Recompute** it from the archived raw data. No GPU needed: `make numbers`, or
   `python3 analysis/verify_numbers.py -v -k <section>` to print the recomputed values.
2. **Rebuild** the binaries it rests on. No GPU needed: `make check` rebuilds every cubin, rereads both metadata
   copies, and compares against the archive where one exists.
3. **Rerun** the experiment on a B200: `./scripts/reproduce_all.sh <step>`, then compare `out/<step>/` with the
   dataset listed below.

The "Step" column below names a step in `scripts/reproduce_all.sh`. "Check" quotes the start of the claim as
`verify_numbers.py -v` prints it. Data paths are relative to `data/`. For when each dataset was recorded and on
which driver, see [data/README.md](data/README.md).

## §0 TL;DR

| Claim | Step (B200) | Data | Check / script |
|---|---|---|---|
| vec_add, one byte: 32 → 1 CTA/SM, 1.0 → 10.0 ms | `hero` | `hero_vec_add_summary.csv`, `hero_vec_add_grid1480W1000.csv` (per CTA), `hero.json` | §0 "vec_add, 1,480 CTAs" |
| The byte is a dial: `min(32, floor(128/VRC))`, stops {1–12, 14, 16, 18, 21, 25, 32} | `dial`, `vrc_sweep` | `vrc_sweep_20261228/` (every value 0x00–0x80) | §0 "the dial" |
| `cuobjdump -elf` shows the copy the driver ignores | — (CPU) | `section2/mercury_readelf_P1a.txt` | `make inspect` |

## §1 The Mystery of the All-Zero Addresses

| Claim | Step (B200) | Data | Check / script |
|---|---|---|---|
| 768 CTAs, 32 columns: late relinquish gives 0 overlaps and all-zero addresses; early gives 1,620 and 620 | `probe_768` | `probe_grid768W1000.csv` | §1 "768 CTAs" |
| How far did the second CTA go? The three relinquish placements | `hero_toggles` | `hero_toggles_20261228/` (`hero_toggles.csv` is rebuilt by `analysis/make_hero_toggles_csv.py`) | §1 "SPLIT_SLEEP" |
| The allocation that never happened: dormant kernel, 1,480 CTAs, 1,000 vs 10,009 µs | `probe_1480` | `probe_grid1480W1000.csv` | §1 "1,480 CTAs" |
| Relinquish without allocating: occupancy API 1, 32 live | `probe_4736` | `followup_20261213/probe_grid4736W1000*` | §1 "4,736 CTAs" |

## §2 Where Did the Permit Come From?

| Claim | Step | Data | Check / script |
|---|---|---|---|
| Sidenote [3]: six kernels and a process of elimination | `isolate_768` (B200); `make isolation` (CPU) | `section2/isolation_matrix.csv`, `isolate_eiattr.csv`, `isolate_summary.txt`, `section2/elf_*.txt` | §2 "isolation matrix"; `scripts/isolation_check.sh` |
| …and the cooperative-instruction records ruled out | `isolate_768` | `section2/coop_confound_ruled_out.md` | — |
| Sidenotes [4]–[5]: two copies, four experiments | `patch`, `patch_trace` | `patch_results.csv`, `patch_trace_*.csv`, `hero_dormant.json`, `timing_confirm_20261213/patch_results.csv` | §2 "Sidenote [5]" (×2) |
| A flag or a count? 0x40 → 2, 0x41 → 1, 0x2A → 3, 0x2B → 2 | `followup_caps`, `vrc_sweep`, `part2` | `followup_20261213/followup_caps.csv`, `vrc_sweep_20261228/`, `part2/pool_lock.csv` | §2 "pool = 128" |
| Following the byte into the launch descriptor (QMD word 37 & word 35) | `qmd` | `qmd_20261227/qmd_vrc_probe_b200.log` | §2 "QMD" |
| Sidenote [7]: reading the finalized instructions back from VRAM (`PROGRAM_ADDRESS` via device `LDG` on `vec_add`; auxiliary `cuda-gdb`/`ncu` check in `followup_20261213/`) | `qmd` (primary); `sass` (auxiliary) | `qmd_20261227/qmd_vrc_probe_b200.log`, `followup_20261213/followup_sass_*` | §2 "QMD"; `make inspect` |
| Whose pool is it? 48 vs 49 across two streams | `concurrent_xf`, `part2` | `xf4_concurrent.log`, `followup_20261213/xf_stdout.log`, `part2/pool_knife_edge.csv` | §2 "48 vs 49" |
| Sidenote [10]: stream priority | `patch` (HOL stage) | `hol_control.csv`, `timing_confirm_20261213/hol_control.csv` | — |
| `cta_group::2`: two CTAs, how many permits? Half a pair. Same pool? | `cta2x` | `cta2_results.csv`, `cta2_cross_results.csv`, `cta2x_20261229/` | §2 "cta_group::2", "half a pair" |

## §3 So Just Relinquish Early?

| Claim | Step (B200) | Data | Check / script |
|---|---|---|---|
| What does it cost to get in? | `patch` (perf-cliff stage), `cliff_lab` | `perf_cliff_summary.csv`, `cliff_lab_20261213/` | §3 "admission cost" |
| Running out of 512 columns with 448 | `patch`, `cliff_lab` | `perf_cliff_*.csv`, `timing_confirm_20261213/perf_cliff_*.csv` | §3 "512 columns", "2,072 CTAs", "another B200" |
| Lab notebook: how long should the seventeenth CTA wait? | `patch` | `perf_cliff_ctas_14_15_16.csv` | §3 "longest allocator wait" |
| What happened to the eighteenth CTA? `floor(512/N) + 1` | `probe_4736` | `followup_20261213/probe_grid4736W1000*` | §3 "4,736 CTAs" (×2); `analysis/refill_*.py`, `zero_spread.py` |
| How many SMs does it take to hold up a GPU? Why these SMs? | `cliff_lab`, `part2`, `part2_followup` | `cliff_lab_20261213/die_map.csv`, `part2/cadence_*.csv`, `part2/die_ping_sym_gpuC.csv` | §3 "die map" (×2), "release -> next admission"; `analysis/die_masks.py` |
| Why did the split disappear at 256 columns? | `probe_4736` | `followup_20261213/probe_grid4736W1000.csv.gz` | `analysis/own_zero.py`, `race_4736.py` |
| Lab notebook: accounting for the last few admissions | `probe_4736`, `sdepth`, `hold` | `sdepth_20261230/`, `hold_20261230/` | `analysis/refill_4736.py`, `sdepth_an.py`, `hold_an.py`, `step_anatomy.py` |
| What if the CTAs did some work? vec_add shapes | `cliff_lab` | `cliff_lab_20261213/first_run/` | §3 "vec_add 2^28"; `analysis/vecadd_callback.py` |
| Once was quite enough. Sidenotes [10]–[11]: warps and permits | `admit`, `admit_gsctl` | `admit_20261231/` | §3 "admission interval", "sidenote [11]", "final vec_add table"; `analysis/admit_an.py` |
| Sidenote [1]: measuring a few microseconds with `%globaltimer` (epoch, 32 ns tick, cross-SM skew) | `timing_audit` | `timing_confirm_20261213/` | — |
| Sidenotes [5]–[7]: SM clocks, timing a conversation, the two reference SMs | `part2`, `part2_followup`, `cliff_lab` | `part2/cadence_*.csv`, `part2/die_ping_sym_gpuC.csv`, `cliff_lab_20261213/die_map.csv` | §3 "die maps on the 70/78 GPUs" |

## §4 What Do Real Kernels Do?

| Claim | Command | Data | Check |
|---|---|---|---|
| 2,599 allocating kernels in prebuilt libraries; 2,472 relinquish, 127 don't | `python3 tools/tmem_audit.py <wheels' .so files> -o audit.csv` (CPU) | `audit/static_prebuilt_20261026_all.csv.gz`, `audit_static_20261026.md` | §4 "2,599 kernel instances", "targets" |
| JIT-compiled DeepGEMM and cuBLAS kernels | same, on JIT-cache cubins | `audit/jit_deepgemm_cublas_20261026_flagged.csv` | §4 "JIT scan" |
| Why would anybody want column zero? | — | upstream source links in the post | — |

`audit_static_20261026.md` lists the packages and versions that were scanned. Unit tests: `make test`.

## §5 The Work Before the Allocator (PDL)

| Claim | Step (B200) | Data | Check |
|---|---|---|---|
| PDL × VRC: B overlaps on 0 / 0 / 148 / 148 SMs | `part2` | `part2/pdl_results.csv`, `timing_confirm_20261213/pdl_results.csv` | §5 "PDL, 1 warp", "PDL control" |
| Did we need the second stream? 48 vs 49 in one stream | `part2` | `part2/pdl_results.csv` | §5 "48 vs 49 in one stream" |
| Sidenote [4]: two really did land on each SM (296 CTAs, 48 / 49 under PDL) | `part2` | `part2/pdl_results.csv` (`KNIFE_PDL_*`), `timing_confirm_20261213/pdl_results.csv` | §5 "48 vs 49 in one stream" |

## Epilogue: Could I Have the Dial?

| Claim | Step (B200) | Data | Check |
|---|---|---|---|
| A VRC cap of 8 CTAs/SM lets all 592 dependent CTAs in; dummy shared memory lets none in | `b1b2` | `b1b2_20261231/b1b2_vs_vrc_reps_rev2.csv` | §E "cap at 8 CTAs/SM" |
| Sidenote [1]: fewer resident CTAs, same runtime? | `part2` | `timing_confirm_20261213/pdl_results.csv` | §E "sidenote [1]" |
| Sidenote [2]: where did 32 KiB come from? (`carveout=8`, 3 KiB pad → 32 KiB config, 4 KiB/CTA incl. 1 KiB driver-reserved) | `part2` (`u3` carveout + `ncu`) | `part2/u3_ncu.csv` (`c8_3K`, launch ID 20), `part2/u3_carveout.csv` | §E "sidenote [2]" |

## Known differences between the post and a fresh run

- **Microsecond timings** move by a few percent between runs, and more between drivers. Counts (occupancy caps,
  live CTAs, overlapping pairs, co-resident CTAs) do not move.
- **The fast/slow SM split** (§3) is a property of each GPU. The archived B200 datasets split 70/78 and 74/74
  (faster/slower). Yours will have its own split, and every per-die number follows it.
- **SASS addresses.** The listing in §1 shows the relinquish at `/*0a30*/`. With nvcc 13.1.115, the single-kernel
  cubin from `make isolation` has it at `/*0360*/` (as in `data/section2/section2_permit.json`). The full
  `tcgen05_probe` cubin has 11 relinquish sites, none of them at `0a30`. The instruction is the same.
- **Patched-byte file offsets** (`0x622` / `0x111e` for `vec_add`) are for nvcc 13.1.115. Other versions move
  them. The tools find the record by section and attribute id, never by a fixed offset.
