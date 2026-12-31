#!/usr/bin/env python3
"""Check every number in "What If the CTAs Did Some Work?" against the first cliff_lab run (data/cliff_lab_20261213/first_run).

usage: vecadd_callback.py [DIR]   (default data/cliff_lab_20261213/first_run: vecadd_shapes.csv,
       cliff_summary.csv, cliff_ctas.csv.gz)

All three files come from the SAME process on the SAME B200 (driver 620.70.10).
The vec_add times are CUDA-event means over 20 back-to-back launches, after 3 warm-up launches,
with one measurement per configuration. The cliff traces are %globaltimer per CTA, rep 0 only.

The test: does (CTAs per SM) x (the admission interval measured on this GPU with sleeping CTAs)
explain the early-relinquish time? As a FLOOR it does (1.8x for flat); as a SUM it fits flat_256
but not the 32-thread toy, and as a pure floor it fits the toy but not flat_256 (688 vs 439 ns/CTA).
"""
import csv
import gzip
import statistics as st
import sys
from collections import defaultdict

from pathlib import Path
d = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent / "data/cliff_lab_20261213/first_run")
shapes_p, summ_p, ctas_p = d / "vecadd_shapes.csv", d / "cliff_summary.csv", d / "cliff_ctas.csv.gz"
NSM = 148

# ---------------------------------------------------------------- 1. the vec_add table
rows = list(csv.DictReader(open(shapes_p)))
t = {(r["shape"], int(r["log2n"]), int(r["gate"])): r for r in rows}
assert all(int(r["bad"]) == 0 for r in rows), "a result check failed"

print("== vec_add, n = 2^28 (gate 0 plain / 1 dormant / 2 dormant + relinquish at entry)")
print(f"{'shape':10} {'grid':>7} {'CTA/SM':>8} {'occ0':>4}  {'plain ms':>8} {'TB/s':>5}  "
      f"{'dorm':>6} {'early':>6}  {'early-plain us':>14}")
for shape in ("gs_1024x2", "gs_1024x1", "gs_256x8", "flat_256"):
    p, d, e = (t[(shape, 28, g)] for g in (0, 1, 2))
    mp, md, me = (float(x["ms"]) for x in (p, d, e))
    grid = int(p["grid"])
    print(f"{shape:10} {grid:7d} {grid / NSM:8.1f} {p['occ_api']:>4}  {mp:8.4f} {float(p['gbps']) / 1e3:5.2f}  "
          f"{md / mp:5.2f}x {me / mp:5.2f}x  {(me - mp) * 1e3:14.1f}")

fp, fe = float(t[("flat_256", 28, 0)]["ms"]), float(t[("flat_256", 28, 2)]["ms"])
gp, ge = float(t[("gs_256x8", 28, 0)]["ms"]), float(t[("gs_256x8", 28, 2)]["ms"])
print(f"\nplain flat vs plain grid-stride : {gp / fp:.3f}x  (flat is the faster plain kernel)")
print(f"early flat vs early grid-stride : {fe / ge:.3f}x  (flat is the slower once it carries the byte)")

# ---------------------------------------------------------------- 2. extra time per admitted CTA
print("\n== early minus plain, per CTA per SM (meaningful only if admissions and additions serialize)")
pts = []
for log2n in (26, 28):
    p = float(t[("flat_256", log2n, 0)]["ms"]); e = float(t[("flat_256", log2n, 2)]["ms"])
    per_sm = int(t[("flat_256", log2n, 0)]["grid"]) / NSM
    extra_us = (e - p) * 1e3
    pts.append((per_sm, extra_us))
    print(f"flat 2^{log2n}: {per_sm:7.1f} CTAs/SM  extra {extra_us:7.1f} us  -> {extra_us / per_sm * 1e3:5.1f} ns/CTA")
(x0, y0), (x1, y1) = pts
print(f"slope between the two sizes      : {(y1 - y0) / (x1 - x0) * 1e3:5.1f} ns/CTA")
print(f"grid-stride 256x8 (8 CTAs/SM)    : extra {(ge - gp) * 1e3:5.1f} us")

# ---------------------------------------------------------------- 3. this GPU's sleeping-CTA admission interval
summ = list(csv.DictReader(open(summ_p)))
span = defaultdict(list)
for r in summ:
    span[(r["variant"], int(r["bps"]), int(r["work_us"]))].append(float(r["span_us"]))
print("\n== same GPU, sleeping CTAs: dormant+relinquish minus plain (median of 3 reps)")
xs, ys = [], []
for w in (5, 50):
    for bps in (12, 14, 16):
        ex = st.median(span[("DORMANT_RELINQUISH", bps, w)]) - st.median(span[("NO_TCGEN05", bps, w)])
        if w == 50:
            xs.append(bps); ys.append(ex)
        print(f"W={w:2d} us  {bps:2d}/SM  extra {ex:6.2f} us")
slope_span = (ys[-1] - ys[0]) / (xs[-1] - xs[0])
print(f"span slope (W=50, 12->16/SM)     : {slope_span * 1e3:5.1f} ns/CTA")

ev = defaultdict(list)
for r in csv.DictReader(gzip.open(ctas_p, "rt")):
    if r["variant"] == "DORMANT_RELINQUISH" and r["bps"] == "16" and r["work_us"] == "50":
        ev[int(r["smid"])].append(int(r["t_pre_ns"]))
assert len(ev) == NSM, len(ev)
med = {}
for sm, ts in ev.items():
    ts.sort()
    med[sm] = st.median(b - a for a, b in zip(ts, ts[1:]))
groups = defaultdict(int)
for v in med.values():
    groups[v] += 1
print("per-SM median entry-to-entry interval (ns : SMs):",
      ", ".join(f"{k:.0f}:{v}" for k, v in sorted(groups.items())))
L_eff = NSM / sum(1 / v for v in med.values())
print(f"effective interval (rates add)   : {L_eff:5.1f} ns")

# ---------------------------------------------------------------- 4. which model? (sum vs floor)
# Single-wave sleeping kernels: extra = admission chain, so subtraction is valid.
# Multi-wave vec_add: admissions can overlap additions -> T_early >= max(T_plain, N * L) (floor), and
# T_plain + N * L only if they serialize. Totals alone cannot separate "sum at L" from "floor at a larger L".
print("\n== early-relinquish total vs the two models")
for sh, n in (("toy_32thr", 24), ("flat_256", 26), ("flat_256", 28)):
    p = float(t[(sh, n, 0)]["ms"]) * 1e3; e = float(t[(sh, n, 2)]["ms"]) * 1e3
    N = int(t[(sh, n, 0)]["grid"]) / NSM
    for name, L in (("460", 460.0), ("this GPU", L_eff)):
        NL = N * L / 1e3
        print(f"{sh:9} 2^{n} L={name:8} measured {e:7.1f} us  sum {p + NL:7.1f} ({e / (p + NL) - 1:+6.1%})  "
              f"floor {max(p, NL):7.1f} ({e / max(p, NL) - 1:+6.1%})  -> {e / N * 1e3:4.0f} ns/CTA total")
p = float(t[("flat_256", 28, 0)]["ms"]); N = int(t[("flat_256", 28, 0)]["grid"]) / NSM
print(f"flat 2^28 admission floor at 460 ns: {N * 0.46 / 1e3:.3f} ms = {N * 0.46 / 1e3 / p:.2f}x plain (measured 2.71x)")
