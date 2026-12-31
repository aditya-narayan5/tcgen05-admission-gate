#!/usr/bin/env bash
# usage: ./vrc_table.sh ./your_binary
set -euo pipefail
BIN="$1"

echo "== EIATTR_VRC_CTA_INIT_COUNT per kernel"
cuobjdump -elf "$BIN" | awk '
  /\.nv\.info\./ && !/\.nv\.info[[:space:]]*$/ {
      match($0, /\.nv\.info\.[^[:space:]]+/)
      k = substr($0, RSTART + 9, RLENGTH - 9); seen[k] = 1; next }
  /Attribute:/ { attr = $2; next }
  /Value:/ && attr == "EIATTR_VRC_CTA_INIT_COUNT" {
      v = $0; sub(/.*Value:[[:space:]]*/, "", v); vrc[k] = v; attr = "" }
  END { for (k in seen) printf "%-8s %s\n", (k in vrc ? vrc[k] : "absent"), k }
' | sort -k2 | cu++filt

echo
echo "== UVIRTCOUNT and TMEM allocator ops per kernel (granule count is the UMOV before FIND_AND_SET)"
cuobjdump -sass "$BIN" | awk '
  /Function :/ { fn = $3 }
  /UVIRTCOUNT|UTCATOMSWS/ { printf "%s:\n    %s\n    %s\n", fn, prev, $0 }
  { prev = $0 }
' | cu++filt