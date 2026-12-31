# Blackwell's tcgen05 admission gate: companion repository

Code and raw data behind **[One metadata byte makes `vec_add` 10× slower](https://inferhaus.com/writing/tcgen05-admission-gate)** (Blackwell `sm_100a`, B200).

`vec_add` has no tensor-core code at all. Change one byte of its metadata, `EIATTR_VRC_CTA_INIT_COUNT`,
from `0x00` to `0x80`, and a B200 admits **1 CTA per SM instead of 32**. Runtime goes from **1 ms to 10 ms**.
The instructions don't change. Patch the copy of the byte that `cuobjdump -elf` shows you and nothing happens,
because the driver reads a second copy inside the Mercury capsule (`.nv.merc.nv.info.<kernel>`).

## Reproduce it in one command

On a machine with a B200 and the CUDA toolkit (13.1 or newer):

```bash
git clone https://github.com/aditya-narayan5/tcgen05-admission-gate.git && cd tcgen05-admission-gate
make hero
```

`make hero` compiles `src/vec_add.cu` with nvcc and builds `hero/one_byte.cu`. That one program finds the byte
in both copies, patches it in memory, loads each variant with `cuModuleLoadData` and launches 1,480 one-warp
CTAs that each hold for 1 ms. On a B200 it takes about 5 seconds, compiling included:

```console
$ make hero
NVIDIA B200, 148 SMs, sm_100, driver API 13050
vec_add: 1480 CTAs of one warp (10 per SM), each holding for 1 ms

                                  .nv.info  .nv.merc  occupancy API   peak live/SM     runtime
original (nvcc output)                0x00      0x00             32             10     1.00 ms
patch the copy cuobjdump shows        0x80      0x00             32             10     1.00 ms
patch the Mercury copy                0x00      0x80              1              1    10.00 ms

The three binaries differ by one byte; their instructions are identical. c = a + b checked: all correct
Reproduced: only the Mercury copy of the byte matters, and it serializes the SM.
```

Peak live is 10 rather than 32 because the grid has 10 CTAs per SM. The program exits 0 and prints
`Reproduced: …` when the last row drops to 1 CTA per SM and runs more than 5 times slower. Otherwise it exits 3
and asks you to open an issue with its output.

**The byte is a dial, not a switch.** `make dial` patches the Mercury copy to twelve values from `0x00` to `0x80`,
and launches 33 CTAs per SM for each value:

```console
$ make dial
NVIDIA B200, 148 SMs, sm_100, driver API 13050
vec_add: 4884 CTAs of one warp (33 per SM), each holding for 0.5 ms

Only the Mercury copy is patched. Predicted CTAs/SM = min(32, floor(128 / VRC)).

   VRC  decimal  predicted  occupancy API   peak live/SM     runtime
  0x00        0         32             32             32     1.00 ms
  0x04        4         32             32             32     1.00 ms
  0x05        5         25             25             25     1.00 ms
  0x09        9         14             14             14     1.50 ms
  0x0a       10         12             12             12     1.50 ms
  0x10       16          8              8              8     2.50 ms
  0x20       32          4              4              4     4.50 ms
  0x2a       42          3              3              3     5.51 ms
  0x2b       43          2              2              2     8.51 ms
  0x40       64          2              2              2     8.51 ms
  0x41       65          1              1              1    16.52 ms
  0x80      128          1              1              1    16.52 ms

Every value admitted exactly min(32, floor(128 / VRC)) CTAs per SM.
```

`0x40` → 2, `0x41` → 1, `0x2A` → 3 and `0x2B` → 2 pin the per-SM pool at exactly 128 units. Each runtime is
`ceil(33 / cap)` waves of 0.5 ms. `./build/one_byte --byte 0x30` tries any single value. The program refuses
values above `0x80` (see [Safety](#safety)).

Both transcripts are from a run of this repository as committed: a fresh copy, in the stock
`nvidia/cuda:13.1.0-devel-ubuntu24.04` container (nvcc 13.1.80), on a B200 with driver 620.70.10. They match
the post's original measurements (`data/hero.json`, `data/vrc_sweep_20261228/`).

### No B200? Look at the byte anyway

```console
$ make inspect
vec_add's EIATTR_VRC_CTA_INIT_COUNT is stored twice. Record format: 02 = EIFMT_BVAL, 4a = the attribute.
  .nv.info.vec_add             record 02 4a 00 00   value byte 0x00 at file offset 0x622
  .nv.merc.nv.info.vec_add     record 02 4a 00 00   value byte 0x00 at file offset 0x111e
wrote build/vec_add_info0x80.cubin (differs from the original in 1 byte, at 0x622)
wrote build/vec_add_merc0x80.cubin (differs from the original in 1 byte, at 0x111e)

What 'cuobjdump -elf' reports for each file (it prints only the .nv.info copy):
  vec_add.cubin            EIATTR_VRC_CTA_INIT_COUNT = 0x0
  vec_add_info0x80.cubin   EIATTR_VRC_CTA_INIT_COUNT = 0x80
  vec_add_merc0x80.cubin   EIATTR_VRC_CTA_INIT_COUNT = 0x0

Instructions: SASS of both patched files vs the original:
  vec_add_info0x80.cubin: identical
  vec_add_merc0x80.cubin: identical
```

That is the trap in the post. The cubin that `cuobjdump` says is charged (`info0x80`) runs at full occupancy.
The one it says is clean (`merc0x80`) is the one that runs 1 CTA per SM. `make inspect` needs only nvcc and
cuobjdump. The offsets above are the same with nvcc 13.1.80 and 13.1.115. Other versions may move them,
which is why the program finds the record by section and attribute rather than by offset.

## Check every other number without a GPU

```bash
make check
```

This builds everything and checks everything that doesn't need a GPU. It takes about 20 s with `make -j8` and
needs nvcc 13.1+ and Python 3.10+. `make check` runs `inspect`, plus:

- **`cubins`.** Rebuilds every patched cubin the experiments load. Each builder asserts that its output differs
  from the nvcc output only in the intended attribute bytes. With nvcc 13.1.115 the generated headers are
  byte-identical to the ones that ran on the B200.
- **`numbers`.** `analysis/verify_numbers.py` recomputes the post's numbers from the raw CSVs and logs in
  `data/`, section by section, and checks them: 37 checks, standard-library Python, about 3 s. Run
  `python3 analysis/verify_numbers.py -v` to see each recomputed value and the files it came from, or add
  `-k 3` for one section.
- **`build`.** Compiles every experiment harness in `src/`.
- **`test`.** The static auditor's unit tests (needs `pytest`).

[REPRODUCE.md](REPRODUCE.md) maps every section of the post to its harness, dataset, analysis script and check.

## Rerun the experiments

```bash
make reproduce                          # everything, on one B200, about 15 min; results in out/
./scripts/reproduce_all.sh probe_768    # or individual steps (names are listed in the script)
```

Each step writes CSVs and a `stdout.log` to `out/<step>/`. Occupancy caps, residency and overlap counts should
match `data/` exactly. Microsecond timings vary slightly from run to run. Which SMs are fast and which are slow
varies from GPU to GPU (see [data/README.md](data/README.md)).

## Audit your own binaries

`tools/tmem_audit.py` reads any `sm_10x` cubin, fatbin or shared library. It writes one CSV row per kernel. Each
row gives both copies of the VRC byte, the allocations, deallocations and relinquishes in the SASS, the columns
requested, `cta_group`, and how many MMAs come before the first relinquish. The script's docstring explains
every column and flag.

```bash
python3 tools/tmem_audit.py /path/to/libsomething.so -o audit.csv
tools/vrc_table.sh some.cubin           # quick per-kernel VRC + UVIRTCOUNT summary
```

## Repository layout

```text
hero/one_byte.cu      the one-byte result as a single program (make hero / dial / inspect)
src/                  the B200 experiment harnesses and the kernels they patch, one per part of the post
src/isolation/        the six-kernel process of elimination from §2 (compile with nvcc -cubin, diff with tools/)
tools/                Mercury-aware ELF patcher, cubin builders, attribute differ, static auditor (+ tests)
analysis/             verify_numbers.py and the scripts that turn per-CTA traces into the post's tables
data/                 the raw CSVs and logs from the B200 runs the post reports (see data/README.md)
scripts/              reproduce_all.sh
```

[MANIFEST.md](MANIFEST.md) lists every file and why it is here.

## Requirements

- **To look and check:** CUDA toolkit 13.1+ (`nvcc`, `cuobjdump`), Python 3.10+, GNU make and bash.
  The Python code uses only the standard library; `pytest` is needed only for `make test`
  (`pip install -r requirements.txt`).
- **To run:** an NVIDIA B200 (`sm_100`). Everything is built with `-gencode arch=compute_100a,code=sm_100a`.
  With nvcc 13.1, plain `-arch=sm_100a` also emits a generic `compute_100` PTX pass, which rejects `tcgen05`
  instructions.
- The post's data came from three driver versions: 580.95.05, 620.70.06 and 620.70.10. Occupancy, residency and
  overlap results were identical on all three.

## Safety

The tools never write a VRC value above `0x80`. A charge above the pool's 128 units can't be satisfied on an
empty SM, and what the hardware does then is untested. The larger harnesses run each stage in a forked child with
a wall-clock timeout, and `scripts/reproduce_all.sh` puts a 10-minute `timeout` around every step, so a stuck
stage gets killed rather than left holding the GPU.

One experiment is deliberately left out. `tcgen05.relinquish_alloc_permit` always returns `0x80`, so a kernel
patched to charge `0x40` that relinquishes returns more than it took. On its own that kernel behaves normally
(`followup_lab caps`, arm `F_relonly_0x40`). Its effect on *other* kernels sharing the SM was not tested on shared
cloud GPUs, because a wedged pool might need a GPU reset. If you have a B200 you can reset and you try it, please
open an issue.

## What this is, and isn't

`EIATTR_VRC_CTA_INIT_COUNT`, `.nv.merc.nv.info`, `UVIRTCOUNT.DEALLOC.SMPOOL` and the QMD field names come from
NVIDIA's binaries and public headers. Their behaviour here was measured, not documented. Each statement in the
post is the simplest model consistent with every controlled experiment in this repository. The post is the
narrative; this repository is the evidence.

## Related work & references

This investigation began in October 2026; the dated records in `data/` cover the October initial discovery and static audit, December core experiments and QMD captures, and late-December follow-ups collected while writing the post.

### Community investigations
- Zihao Ye described the link between relinquishing the permit, concurrent CTAs and CUDA's occupancy
  calculation: https://x.com/ye_combinator/status/2114300852139896892
- Gau Nernst independently published observations on the allocation sequence, `EIATTR_VRC_CTA_INIT_COUNT` and
  the SM admission pool: https://x.com/gaunernst/status/2137383949966204935
- Grigory Evko's notes on Mercury and nvlink:
  https://gh.evko.io/crucible-notes/nvlink/mercury/capmerc-format.html

### Architecture headers & audited production kernels
- NVIDIA PTX ISA (`tcgen05.alloc`, `tcgen05.dealloc`, `tcgen05.relinquish_alloc_permit`) and NVIDIA
  [`open-gpu-doc`](https://github.com/NVIDIA/open-gpu-doc) (`clcdc0qmd.h` / `clcbc0qmd.h` QMD definitions).
- [CUTLASS `sm100_gemm_tma_warpspecialized.hpp`](https://github.com/NVIDIA/cutlass/blob/b46b16d/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp)
  and [`examples/93_blackwell_low_latency_gqa/tgv_gqa.cuh`](https://github.com/NVIDIA/cutlass/blob/b46b16d/examples/93_blackwell_low_latency_gqa/tgv_gqa.cuh)
- [DeepGEMM `sm100_bf16_gemm.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/5081f85/deep_gemm/include/deep_gemm/impls/sm100_bf16_gemm.cuh)
- [FlashInfer `tgv_gemm.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/include/flashinfer/gemm/tgv_gemm.cuh)
  and [`cake_fmha_dcp_spec_bf16_v4_split7.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/csrc/dcp/cake_fmha_dcp_spec_bf16_v4_split7.cuh)
- [vLLM `csrc/kimi_k3/attn_res_kernel.cu`](https://github.com/vllm-project/vllm/blob/5df63a7/csrc/kimi_k3/attn_res_kernel.cu)

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
