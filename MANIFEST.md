# Manifest

Every file in this repository and its role.
The aim is that a reader can reproduce the post's main result with one command, check every other number
without a GPU, and rerun any experiment on a B200.

## Top level

| File | Why |
|---|---|
| `README.md` | Puts the main result first: `make hero` on a B200, `make inspect` without one. Then the CPU checks, rerunning experiments, requirements and safety notes. |
| `REPRODUCE.md` | Maps each section of the post to its harness, dataset, analysis script and check, so any single claim can be traced. |
| `MANIFEST.md` | This file: what is in the repository and why. |
| `Makefile` | One entry point for everything. `make` alone prints the targets and which of them need a GPU. |
| `LICENSE` | Apache License 2.0, unmodified text. |
| `NOTICE` | The Apache-2.0 copyright notice, and a note that NVIDIA's internal names are quoted, not their code. |
| `requirements.txt` | Only `pytest`, for `make test`. Everything else in Python uses the standard library, so `make check` works on a bare Python install. |
| `.gitignore` | Keeps `build/` and `out/` (generated) and Python caches out of the repository. |
| `.gitattributes` | Stops git from rewriting line endings in `data/`, so the archived logs stay byte-for-byte as recorded. |

## `hero/`: the main result as one program

| File | Why |
|---|---|
| `hero/one_byte.cu` | The TL;DR as a single program. It loads the vec_add cubin nvcc builds and finds `EIATTR_VRC_CTA_INIT_COUNT` in both metadata copies by walking the ELF sections, rather than relying on a hard-coded offset. It patches each copy in memory and launches all three variants. It prints occupancy, peak live CTAs per SM, runtime, and whether the result reproduced (exit code 0 or 3). `--dial` sweeps the byte. `--inspect` builds without libcuda, for machines with no GPU. Written for this repository, so that the main result needs no prebuilt header, no Python and no reading of the larger harnesses. |

## `src/`: the experiment harnesses

Each harness is the program that produced one or more datasets in `data/`. Each writes its CSVs to `$OUT_DIR`.

| File | Why (section of the post) |
|---|---|
| `vec_add.cu` | The vec_add kernel with no tensor-core code: the subject of `make hero` (§0). |
| `hero_vec_add_bench.cu` | The archived version of the main result, with full per-CTA traces (`data/hero_vec_add_*`, `hero.json`). |
| `tcgen05_probe.cu` | §1–§2: probes A–F, the dead-code isolation matrix, two-stream experiments. |
| `hero_toggles.cu` | §1: early, split and late relinquish in one process. Includes `tcgen05_probe.cu`. |
| `patch_kernels.cu` | The kernels whose bytes get patched (plain, dormant, relinquish-only), compiled to a cubin by `tools/`. |
| `b200_verify.cu` | §2–§3: the patch matrix, `cta_group::2`, head-of-line control, the capacity cliff. |
| `followup_lab.cu` | §2: live caps for small VRC values, reverse patching, auxiliary cuda-gdb/ncu disassembly capture. |
| `vrc_sweep.cu` | §0/§2: every VRC value 0x00–0x80, the dial. |
| `qmd_vrc_probe.cu` | §2: reads the byte back out of live `QMDV04_01` launch descriptors and reads finalized VRAM SASS at `PROGRAM_ADDRESS` via device `LDG`. |
| `part2_kernels.cu`, `part2_lab.cu` | §2, §3, §5: pool = 128, cadence and die map, PDL × VRC, carveout. |
| `cliff_lab.cu` | §3: die map and capacity cliff in one process; vec_add CTA shapes. |
| `sdepth_lab.cu` | §3: final-refill depth; spinning vs sleeping holds. |
| `admit_lab.cu` | §3 sidenotes [10]–[11]: admission interval vs CTA size and number of relinquishing warps. |
| `b1b2_lab.cu` | Epilogue: a VRC cap vs a dummy-shared-memory cap under PDL. |
| `timing_audit.cu` | Audits the `%globaltimer` measurements everything else relies on (epoch, tick, cross-SM skew). |
| `isolation/k.cu`, `isolation/prelude.cuh`, `isolation/real_plain.cu`, `isolation/relonly.cu` | §2's process of elimination: the plain, dormant and relinquish kernels rebuilt one per cubin, so their metadata can be compared attribute by attribute. `real_plain.cu` and `relonly.cu` are `tcgen05_probe`'s own instantiations, rebuilt alone. |

## `tools/`: patching and inspecting cubins (CPU only)

| File | Why |
|---|---|
| `nvinfo_patch.py` | Finds and patches an EIATTR record in `.nv.info.<kernel>` and/or `.nv.merc.nv.info.<kernel>`, and refuses to touch anything else. Every patched cubin in the post was made with it. |
| `build_patched_cubins.py`, `build_hero_vec_add.py`, `build_part2_cubins.py`, `build_followup_cubins.py`, `build_sweep_cubins.py` | Compile a kernel file, patch it, assert that only the intended bytes changed, and embed the results in a header for a harness. With nvcc 13.1.115 they reproduce the headers used on the B200 byte for byte. |
| `walk_nvinfo.py` | Prints the raw records of one metadata section with file offsets. This is how the byte was found twice (§2, sidenote [4]). |
| `eidiff.py` | Diffs the attributes of two `cuobjdump -elf` dumps, tagging layout vs semantic differences (§2). |
| `isolate_elf_diff.py` | Per-kernel attribute differ for multi-kernel binaries (`isolate_eiattr.csv`). |
| `vrc_table.sh` | A quick per-kernel table of VRC and permit instructions, for any binary. |
| `tmem_audit.py`, `test_tmem_audit.py` | §4's static audit of 2,599 kernels: reads any `sm_10x` binary and reports allocation, relinquish and VRC per kernel. Includes unit tests. Useful beyond the post, for auditing your own kernels. |

## `analysis/`: from raw data to the post's numbers (standard-library Python)

| File | Why |
|---|---|
| `verify_numbers.py` | Recomputes 37 of the post's claims from `data/` and checks them. This is `make numbers`. Each check names its section and files, so a failing number can be traced. |
| `_paths.py` | Lets every analysis script run from any directory with no arguments, and read `.csv.gz` transparently. |
| `make_hero_toggles_csv.py` | Rebuilds `data/hero_toggles_20261228/hero_toggles.csv` from the two probe CSVs (verified byte-identical). |
| `vecadd_callback.py` | §3 "What If the CTAs Did Some Work?": every number in that section from the first `cliff_lab` run. |
| `admit_an.py` | §3 "Once Was Quite Enough" and sidenotes [10]–[11]. |
| `die_masks.py` | §3 "Why These Particular SMs?": compares the fast-SM sets of every dataset with per-SM data. |
| `own_zero.py`, `race_4736.py`, `refill_4736.py`, `refill_waits.py`, `zero_spread.py`, `step_anatomy.py` | §3: the 4,736-CTA run, column zero, and the final-refill accounting ("Accounting for the last few admissions"). |
| `sdepth_an.py`, `hold_an.py`, `sround_cliff_lab.py` | §3 lab notebook: final-refill depth, spin vs sleep, final-round admissions by die. |

## `scripts/`

| File | Why |
|---|---|
| `reproduce_all.sh` | Runs every experiment on one B200 (`make reproduce`), or named steps. It gives each step its own output folder and a timeout, keeps going past failures, and prints a summary. |
| `isolation_check.sh` | §2 without a GPU (`make isolation`). It rebuilds the isolation kernels and shows that relinquish-only and dormant differ semantically only in the VRC byte. It also checks that the rebuilt attribute diff and SASS match `data/section2/`. |

## `data/`: the raw results

All raw CSVs and logs from the B200 runs the post reports on, about 42 MB. [data/README.md](data/README.md)
describes every dataset (date, driver, program, contents), the column conventions, the timing methodology, and
the changes made for publication. The data is kept unprocessed because the post's claims are only as good as
the ability to recompute them. Summaries alone would not allow that.

