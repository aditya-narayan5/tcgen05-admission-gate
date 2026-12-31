#!/usr/bin/env python3
"""Numbers for blog §3 "Once Was Quite Enough" and sidenotes [10]-[11] (data/admit_20261231).

usage: admit_an.py [DIR]   (default data/admit_20261231)

Intervals are "rates add" (148 / sum of 1 / per-SM median entry-to-entry interval), median over 3 reps.
Timed rows are CUDA-event means over 20 back-to-back launches (one measurement per configuration).
"""
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent / "data/admit_20261231")
NSM = 148

summ = defaultdict(list)
for r in csv.DictReader(open(d / "admit_summary.csv")):
    assert r["bad"] == "0"
    summ[(r["kernel"], int(r["threads"]), int(r["gate"]))].append(r)
med = lambda k, c: st.median(float(x[c]) for x in summ[k]) if k in summ else float("nan")

print("== admission interval (ns), CTAs that do nothing but get in and relinquish")
print(f"{'threads':>7} {'warps':>5} {'every warp':>10} {'warp 0 only':>11} {'no permit':>9}   rel->next (every warp)")
for thr in (32, 64, 128, 256, 512, 1024):
    g2, g3, g0 = (med(("EMPTY", thr, g), "interval_eff_ns") for g in (2, 3, 0))
    print(f"{thr:7d} {thr // 32:5d} {g2:10.0f} {g3 if thr > 32 else g2:11.0f} {g0:9.0f}   "
          f"{med(('EMPTY', thr, 2), 'rel_to_next_entry_med_ns'):.0f}")
print("\n== same, with the vector addition (flat, 2^26): does the work change the interval?")
for thr in (32, 64, 128, 256, 512, 1024):
    print(f"{thr:7d}  every warp: empty {med(('EMPTY', thr, 2), 'interval_eff_ns'):6.0f}  vadd {med(('VADD', thr, 2), 'interval_eff_ns'):6.0f}"
          f"   warp 0: empty {med(('EMPTY', thr, 3), 'interval_eff_ns'):6.0f}  vadd {med(('VADD', thr, 3), 'interval_eff_ns'):6.0f}")

tm = {(int(r["threads"]), int(r["log2n"]), int(r["gate"])): r for r in csv.DictReader(open(d / "admit_timed.csv"))}
print("\n== flat vec_add, 2^28, CUDA events (ms; x plain)")
for thr in (256, 512):
    p = float(tm[(thr, 28, 0)]["ms"])
    row = [f"{thr:4d} thr  plain {p:.4f}"]
    for g, name in ((1, "dormant"), (2, "every warp"), (3, "warp 0")):
        v = float(tm[(thr, 28, g)]["ms"]); row.append(f"{name} {v:.4f} ({v / p:.2f}x)")
    print("  ".join(row))

print("\n== the floor: CTAs per SM x admission interval, vs the measured early-relinquish time (2^28)")
for thr in (256, 512):
    N = int(tm[(thr, 28, 0)]["grid"]) / NSM
    p = float(tm[(thr, 28, 0)]["ms"]) * 1e3
    for g, name in ((2, "every warp"), (3, "warp 0")):
        L = med(("EMPTY", thr, g), "interval_eff_ns")
        floor = max(p, N * L / 1e3); meas = float(tm[(thr, 28, g)]["ms"]) * 1e3
        print(f"{thr:4d} thr {name:10}: {N:7.1f} x {L:5.0f} ns = {N * L / 1e3:6.1f} us  "
              f"(plain {p:5.1f})  measured {meas:6.1f} us  ({meas / floor - 1:+.1%})")
    L460 = N * 0.46
    print(f"{thr:4d} thr at 460 ns: {L460:6.1f} us = {L460 / p:.2f}x plain")

# ---------------------------------------------------------------- sidenote [3]: faster SMs only (72 on this GPU)
# A median pooled over all CTAs is dominated by the faster SMs (they admit ~60% of CTAs), so report per-SM medians for
# one group. Fast = interval <= 400 ns in EMPTY 32-thread gate 2 (same 72 SMs in all three reps). Median over reps.
per = defaultdict(dict)
for r in csv.DictReader(open(d / "admit_per_sm.csv")):
    if r["kernel"] == "EMPTY":
        per[(int(r["threads"]), int(r["gate"]), int(r["rep"]))][int(r["smid"])] = (
            float(r["interval_med_ns"]), float(r["rel_to_next_entry_med_ns"]))
fast = {s for s, v in per[(32, 2, 0)].items() if v[0] <= 400}
assert all({s for s, v in per[(32, 2, k)].items() if v[0] <= 400} == fast for k in range(3))
print(f"\n== faster SMs only ({len(fast)} fast / {NSM - len(fast)} slow): between arrivals / relinquish -> next arrival")
for thr in (32, 64, 128, 256, 512, 1024):
    out = []
    for g in (2, 3):
        gg = 2 if (thr == 32 and g == 3) else g
        reps = [per[(thr, gg, k)] for k in range(3)]
        iv = st.median(st.median(x[s][0] for s in fast) for x in reps)
        rn = st.median(st.median(x[s][1] for s in fast) for x in reps)
        out.append(f"{iv:5.0f} / {rn:5.0f}")
    print(f"{thr // 32:3d} warps   every warp {out[0]}   first warp {out[1]}")

# ---------------------------------------------------------------- final table: single-run control (mode gsctl)
g = d / "gsctl" / "admit_gsctl.csv"
if g.exists():
    v = defaultdict(list)
    for r in csv.DictReader(open(g)):
        assert r["bad"] == "0"
        v[(r["shape"], int(r["gate"]))].append(float(r["ms"]) * 1e3)
    print("\n== single-run control (gsctl, 2^28, 256 threads): median of 3 reps [min..max] us")
    for gate, name in ((0, "plain"), (1, "dormant"), (2, "every warp"), (3, "warp 0")):
        print(f"{name:10}  " + "   ".join(f"{sh} {st.median(v[(sh, gate)]):7.1f} [{min(v[(sh, gate)]):.1f}..{max(v[(sh, gate)]):.1f}]"
                                        for sh in ("gs_256x8", "flat_256")))
    print(f"flat warp 0 / gs warp 0 = {st.median(v[('flat_256', 3)]) / st.median(v[('gs_256x8', 3)]):.3f}")
