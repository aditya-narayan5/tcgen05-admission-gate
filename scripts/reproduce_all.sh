#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Run every experiment behind the post on one B200, one after another.
# Usage: make reproduce            (builds first; results in out/)
#        OUT_DIR=/some/dir ./scripts/reproduce_all.sh [step ...]
#
# Each step writes its CSVs and a stdout.log to $OUT_DIR/<step>/. A failing step is reported
# and the script moves on; each step is killed after $STEP_TIMEOUT seconds (default 600).
# Expect roughly 15 minutes of GPU time in total. Compare your results
# with data/ using REPRODUCE.md: occupancy caps, residency and overlap counts should match
# exactly; microsecond timings and the fast/slow SM split vary from GPU to GPU.

set -u
cd "$(dirname "$0")/.."
OUT_DIR="${OUT_DIR:-out}"
B=build

#        step              command
STEPS=(
  "hero              $B/one_byte --cubin $B/vec_add.cubin"
  "dial              $B/one_byte --cubin $B/vec_add.cubin --dial"
  "probe_768         $B/tcgen05_probe probe 768 1000 3"
  "probe_1480        $B/tcgen05_probe probe 1480 1000 3"
  "probe_4736        $B/tcgen05_probe probe 4736 1000 3"
  "isolate_768       $B/tcgen05_probe isolate 768 1000 3"
  "concurrent_xf     $B/tcgen05_probe xf"
  "hero_toggles      $B/hero_toggles"
  "hero_vec_add      $B/hero_vec_add_bench 10 1000 3"
  "patch             $B/b200_verify all"
  "patch_trace       $B/b200_verify patch_trace"
  "cta2x             $B/b200_verify cta2x"
  "followup_caps     $B/followup_lab caps"
  "followup_vecadd   $B/followup_lab vecadd"
  "vrc_sweep         $B/vrc_sweep"
  "part2             $B/part2_lab all"
  "part2_followup    $B/part2_lab followup"
  "cliff_lab         $B/cliff_lab all"
  "sdepth            $B/sdepth_lab sdepth"
  "hold              $B/sdepth_lab hold"
  "admit             $B/admit_lab all"
  "admit_gsctl       $B/admit_lab gsctl"
  "b1b2              $B/b1b2_lab"
  "timing_audit      $B/timing_audit"
  "qmd               $B/qmd_vrc_probe"
)

want=("$@")
known=" sass $(for e in "${STEPS[@]}"; do printf '%s ' ${e%% *}; done)"
for s in "${want[@]}"; do
  case "$known" in *" $s "*) ;; *) echo "unknown step '$s'. Steps:$known" >&2; exit 2 ;; esac
done
selected() {
  [ ${#want[@]} -eq 0 ] && return 0
  local s; for s in "${want[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1
}

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
mkdir -p "$OUT_DIR"
ok=(); failed=()
for entry in "${STEPS[@]}"; do
  read -r step cmd <<<"$entry"
  selected "$step" || continue
  dir="$OUT_DIR/$step"; mkdir -p "$dir"
  echo "== $step: $cmd"
  start=$(date +%s)
  if OUT_DIR="$dir" timeout --kill-after=10 "${STEP_TIMEOUT:-600}" $cmd >"$dir/stdout.log" 2>&1; then ok+=("$step"); s=ok; else failed+=("$step"); s=FAILED; fi
  echo "   $s in $(( $(date +%s) - start )) s -> $dir/stdout.log"
  # b1b2_lab prints its table to stdout, one "CSV,"-prefixed line per row (that is how data/b1b2_* was made).
  [ "$step" = b1b2 ] && grep '^CSV,' "$dir/stdout.log" | cut -c5- >"$dir/b1b2_vs_vrc_reps.csv"
done

# Executed-SASS check (sidenote [6] of §2). Needs cuda-gdb and ncu on PATH, so it runs only when asked for:
#   ./scripts/reproduce_all.sh sass
if [ ${#want[@]} -gt 0 ] && selected sass && command -v cuda-gdb >/dev/null && command -v ncu >/dev/null; then
  mkdir -p "$OUT_DIR/sass"
  OUT_DIR="$OUT_DIR/sass" timeout --kill-after=10 "${STEP_TIMEOUT:-600}" $B/followup_lab sass >"$OUT_DIR/sass/stdout.log" 2>&1 && ok+=(sass) || failed+=(sass)
fi

echo ""
echo "passed: ${ok[*]:-none}"
echo "failed: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
