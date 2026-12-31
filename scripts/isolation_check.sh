#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# §2 of the post without a GPU: "Where did the permit come from?"
# Rebuilds the isolation kernels in src/isolation as one cubin each, then shows that
#   1. plain vs dormant differ in exactly the attributes recorded in data/section2/ (VRC 0x00 -> 0x80 among them),
#   2. relinquish-only vs dormant differ in exactly one semantic attribute: EIATTR_VRC_CTA_INIT_COUNT,
#   3. relinquish compiles to UVIRTCOUNT.DEALLOC.SMPOOL 0x80, and both kernels' SASS matches data/section2/sass_*.txt.
#      (The dormant kernel has one too: alloc, relinquish and dealloc all sit in its never-taken branch.)
# Usage: scripts/isolation_check.sh   (or: make isolation)

set -euo pipefail
cd "$(dirname "$0")/.."
NVCC="${NVCC:-nvcc}"; PYTHON="${PYTHON:-python3}"
GENCODE="${GENCODE:--gencode arch=compute_100a,code=sm_100a}"
B=build/isolation
mkdir -p "$B"

build() {  # name source [defines...]
  local name=$1 src=$2; shift 2
  "$NVCC" -std=c++17 -O3 $GENCODE -cubin -Isrc/isolation "$@" "src/isolation/$src" -o "$B/$name.cubin"
  cuobjdump -elf "$B/$name.cubin" >"$B/$name.elf.txt"
}
build plain       k.cu -DK_PLAIN
build dormant     k.cu -DK_DORMANT
build dormant_rel k.cu -DK_DORMANT_REL
build relonly     relonly.cu

echo "1. plain vs dormant (attributes that differ; 'layout' = instruction offsets and sizes):"
"$PYTHON" tools/eidiff.py "$B/plain.elf.txt" "$B/dormant.elf.txt" | tee "$B/plain_vs_dormant.txt" | sed 's/^/   /'
diff -u data/section2/elf_attr_diff_plain_vs_dormant.txt "$B/plain_vs_dormant.txt" >/dev/null \
  && echo "   = data/section2/elf_attr_diff_plain_vs_dormant.txt" \
  || { echo "   DIFFERS from data/section2/elf_attr_diff_plain_vs_dormant.txt (different nvcc?)"; exit 1; }

echo ""
echo "2. relinquish-only vs dormant, semantic attributes only:"
sem=$("$PYTHON" tools/eidiff.py "$B/relonly.elf.txt" "$B/dormant.elf.txt" | grep '^SEMANTIC' || true)
echo "$sem" | sed 's/^/   /'
[ "$(echo "$sem" | wc -l)" = 1 ] && echo "$sem" | grep -q 'EIATTR_VRC_CTA_INIT_COUNT.*0x0.*0x80' \
  || { echo "   expected exactly one semantic difference, the VRC byte"; exit 1; }

echo ""
echo "3. cuobjdump -sass | grep UVIRTCOUNT (the dormant kernel's is inside its never-taken branch):"
for v in dormant_rel dormant; do
  printf "   %-12s %s\n" "$v" "$(cuobjdump -sass "$B/$v.cubin" | grep -o '/\*[0-9a-f]*\*/ *UVIRTCOUNT[^;]*' | tr -s ' ')"
  # Archived listings omit the per-instruction encoding column.
  diff <(cuobjdump -sass "$B/$v.cubin" | sed 's#  */\* 0x[0-9a-f]* \*/##; s/[[:space:]]*$//') \
       <(sed 's/[[:space:]]*$//' "data/section2/sass_$v.txt") >/dev/null \
    && echo "                full SASS = data/section2/sass_$v.txt" \
    || { echo "                SASS differs from data/section2/sass_$v.txt"; exit 1; }
done
