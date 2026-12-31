# SPDX-License-Identifier: Apache-2.0
#
# Companion repository for the blog post on Blackwell's tcgen05 admission gate.
# Run `make` for the list of targets. Targets marked [B200] need an sm_100 GPU; the rest
# need only the CUDA toolkit (nvcc, cuobjdump) and Python 3.10+.

SHELL    := /bin/bash
NVCC     ?= nvcc
PYTHON   ?= python3
GENCODE  ?= -gencode arch=compute_100a,code=sm_100a
NVFLAGS  ?= -std=c++17 -O3
OUT_DIR  ?= out
B        := build

# Every experiment harness in src/ (one binary each).
HARNESSES := tcgen05_probe hero_toggles hero_vec_add_bench b200_verify vrc_sweep followup_lab \
             part2_lab b1b2_lab cliff_lab sdepth_lab admit_lab timing_audit qmd_vrc_probe

.DEFAULT_GOAL := help
.PHONY: help hero dial inspect isolation check build cubins numbers test reproduce clean

help:
	@echo "The result from the top of the post:"
	@echo "  make hero       [B200] flip one byte of vec_add: 32 -> 1 CTAs/SM, 1 ms -> 10 ms"
	@echo "  make dial       [B200] the byte as a dial: min(32, floor(128 / VRC)) CTAs/SM"
	@echo "  make inspect           no GPU: find the byte in both metadata copies, patch it, ask cuobjdump"
	@echo ""
	@echo "Everything else:"
	@echo "  make check             no GPU: inspect + isolation + rebuild every patched cubin + numbers + compile all + tests"
	@echo "  make isolation         no GPU: §2's process of elimination, rebuilt and compared with data/section2"
	@echo "  make numbers           recompute the post's numbers from data/ (stdlib Python, ~3 s)"
	@echo "  make build             compile every experiment harness into build/"
	@echo "  make reproduce [B200]  run every experiment; results go to \$$OUT_DIR (default: out/)"
	@echo "  make test              unit tests for the static auditor (needs pytest)"
	@echo "  make clean"
	@echo ""
	@echo "See README.md for the walkthrough and REPRODUCE.md for the section-by-section map."

# ---------------------------------------------------------------- the hero
$(B)/vec_add.cubin: src/vec_add.cu
	@mkdir -p $(@D)
	$(NVCC) $(NVFLAGS) $(GENCODE) -cubin -o $@ $<

$(B)/one_byte: hero/one_byte.cu
	@mkdir -p $(@D)
	$(NVCC) $(NVFLAGS) $< -lcuda -o $@

$(B)/one_byte_inspect: hero/one_byte.cu
	@mkdir -p $(@D)
	$(NVCC) $(NVFLAGS) -DONE_BYTE_INSPECT_ONLY $< -o $@

hero: $(B)/one_byte $(B)/vec_add.cubin
	./$(B)/one_byte --cubin $(B)/vec_add.cubin

dial: $(B)/one_byte $(B)/vec_add.cubin
	./$(B)/one_byte --cubin $(B)/vec_add.cubin --dial

inspect: $(B)/one_byte_inspect $(B)/vec_add.cubin
	./$(B)/one_byte_inspect --cubin $(B)/vec_add.cubin --inspect --out $(B)
	@echo ""
	@echo "What 'cuobjdump -elf' reports for each file (it prints only the .nv.info copy):"
	@for f in vec_add vec_add_info0x80 vec_add_merc0x80; do \
	  printf "  %-24s EIATTR_VRC_CTA_INIT_COUNT = %s\n" "$$f.cubin" \
	    "$$(cuobjdump -elf $(B)/$$f.cubin | grep -A2 'EIATTR_VRC_CTA_INIT_COUNT' | awk '/Value:/{print $$2; exit}')"; \
	done
	@echo ""
	@echo "Instructions: SASS of both patched files vs the original:"
	@for f in vec_add_info0x80 vec_add_merc0x80; do \
	  if diff -q <(cuobjdump -sass $(B)/vec_add.cubin) <(cuobjdump -sass $(B)/$$f.cubin) >/dev/null; \
	  then echo "  $$f.cubin: identical"; else echo "  $$f.cubin: DIFFERENT"; exit 1; fi; \
	done
	@echo ""
	@echo "On a B200, 'make hero' runs all three: only vec_add_merc0x80 drops to 1 CTA/SM."

# ---------------------------------------------------------------- patched cubins (CPU only)
# Each script compiles a kernel file with nvcc, patches only the intended attribute bytes, asserts
# that nothing else changed, and embeds the cubins in a header for the harness that loads them.
$(B)/patched_cubins.h: tools/build_patched_cubins.py tools/nvinfo_patch.py src/patch_kernels.cu
	$(PYTHON) $<
$(B)/hero_vec_add_cubins.h: tools/build_hero_vec_add.py tools/nvinfo_patch.py src/vec_add.cu
	$(PYTHON) $<
$(B)/part2_cubins.h: tools/build_part2_cubins.py tools/nvinfo_patch.py src/part2_kernels.cu
	$(PYTHON) $<
$(B)/followup_cubins.h: tools/build_followup_cubins.py tools/nvinfo_patch.py src/patch_kernels.cu src/vec_add.cu
	$(PYTHON) $<
$(B)/sweep_cubin.h: tools/build_sweep_cubins.py tools/nvinfo_patch.py src/patch_kernels.cu
	$(PYTHON) $<

CUBIN_HEADERS := $(B)/patched_cubins.h $(B)/hero_vec_add_cubins.h $(B)/part2_cubins.h \
                 $(B)/followup_cubins.h $(B)/sweep_cubin.h
cubins: $(CUBIN_HEADERS)

# ---------------------------------------------------------------- experiment harnesses
$(B)/b200_verify:        $(B)/patched_cubins.h
$(B)/hero_vec_add_bench: $(B)/hero_vec_add_cubins.h
$(B)/qmd_vrc_probe:      $(B)/hero_vec_add_cubins.h
$(B)/part2_lab:          $(B)/part2_cubins.h
$(B)/b1b2_lab:           $(B)/part2_cubins.h
$(B)/followup_lab:       $(B)/followup_cubins.h
$(B)/vrc_sweep:          $(B)/sweep_cubin.h
$(B)/hero_toggles:       src/tcgen05_probe.cu

$(B)/%: src/%.cu
	@mkdir -p $(@D)
	$(NVCC) $(NVFLAGS) $(GENCODE) $< -lcuda -ldl -o $@

build: $(addprefix $(B)/,$(HARNESSES)) $(B)/one_byte

# ---------------------------------------------------------------- checks
isolation:
	NVCC=$(NVCC) PYTHON=$(PYTHON) GENCODE="$(GENCODE)" ./scripts/isolation_check.sh

numbers:
	$(PYTHON) analysis/verify_numbers.py

test:
	PYTHONPATH=tools $(PYTHON) -m pytest -q tools/test_tmem_audit.py

check: inspect isolation cubins numbers build
	@if $(PYTHON) -c "import pytest" 2>/dev/null; then $(MAKE) --no-print-directory test; \
	 else echo "(pytest not installed: skipped 'make test')"; fi
	@echo ""
	@echo "All CPU-side checks passed. On a B200: make hero"

reproduce: build $(B)/vec_add.cubin
	OUT_DIR=$(OUT_DIR) ./scripts/reproduce_all.sh

clean:
	rm -rf $(B) $(OUT_DIR)
