#!/usr/bin/env python3
"""Recompute the blog post's numbers from the raw data in data/ and check them.

    python3 analysis/verify_numbers.py          # every check
    python3 analysis/verify_numbers.py -v       # also print the computed value of each check
    python3 analysis/verify_numbers.py -k 2     # only checks whose section starts with "2"

Standard library only. Each check names the blog section, the claim, the file(s) it reads,
and the value recomputed from them. Exit status 0 means every check passed.
"""
import argparse
import collections
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, PROBE_4736, rows  # noqa: E402

CHECKS = []


def check(section, claim, *files):
    def deco(fn):
        CHECKS.append((section, claim, files, fn))
        return fn
    return deco


def med(xs):
    return st.median(list(xs))


def by(path, *keys, where=None):
    """Group the rows of a CSV by one or more columns."""
    g = collections.defaultdict(list)
    for r in rows(DATA / path):
        if where is None or where(r):
            g[tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]].append(r)
    return g


def close(x, want, tol):
    assert abs(x - want) <= tol, f"got {x}, expected {want} ± {tol}"
    return x


def equal(x, want):
    assert x == want, f"got {x!r}, expected {want!r}"
    return x


def same_sm_overlaps(recs, start="t_pre", end="t_exit"):
    """Pairs of CTAs on the same SM whose [start, end] intervals overlap, and the peak number alive at once."""
    per = collections.defaultdict(list)
    for r in recs:
        per[r["smid"]].append((int(r[start]), int(r[end])))
    pairs = peak = 0
    for v in per.values():
        v.sort()
        for i, (a0, a1) in enumerate(v):
            for b0, _ in v[i + 1:]:
                if b0 < a1:
                    pairs += 1
                else:
                    break
        ev = sorted([(a, 1) for a, _ in v] + [(b, -1) for _, b in v], key=lambda e: (e[0], e[1]))
        live = 0
        for _, d in ev:
            live += d
            peak = max(peak, live)
    return pairs, peak


# ====================================================================== 0. TL;DR and the hero kernel
@check("0", "vec_add, 1,480 CTAs x 1 ms: byte 0x00 -> 32 CTAs/SM, 1.0 ms; 0x80 -> 1 CTA/SM, 10.0 ms", "hero_vec_add_summary.csv")
def _():
    g = by("hero_vec_add_summary.csv", "new_vrc")
    lo, hi = g["0x00"], g["0x80"]
    equal({r["occ_api"] for r in lo} | {r["max_live_per_sm"] for r in lo}, {"32", "10"})
    equal({r["occ_api"] for r in hi} | {r["max_live_per_sm"] for r in hi}, {"1"})
    a = close(med(float(r["span_us"]) for r in lo) / 1e3, 1.0, 0.005)
    b = close(med(float(r["span_us"]) for r in hi) / 1e3, 10.0, 0.01)
    equal({r["verified"] for r in lo + hi}, {"1"})
    return f"{a:.3f} ms -> {b:.3f} ms"


@check("0", "the dial: CTAs/SM = min(32, floor(128 / VRC)) for every byte 0x00..0x80, live and in the occupancy API", "vrc_sweep_20261228/vrc_sweep.csv")
def _():
    seen = set()
    for r in rows(DATA / "vrc_sweep_20261228/vrc_sweep.csv"):
        v = int(r["vrc_dec"])
        want = 32 if v == 0 else min(32, 128 // v)
        assert int(r["occ_api"]) == want and int(r["max_live_per_sm"]) == want and r["ok"] == "1", r
        seen.add(v)
    equal(seen, set(range(129)))
    stops = sorted({min(32, 128 // v) for v in range(1, 129)})
    equal(stops, [*range(1, 13), 14, 16, 18, 21, 25, 32])
    return f"129 values x 2 reps; stops {stops}"


# ====================================================================== 1. The all-zero addresses
def probe_768(variant):
    return [r for r in rows(DATA / "probe_grid768W1000.csv")
            if r["exp"] == "A" and r["variant"] == variant and r["ncols"] == "32" and r["rep"] == "0"]


@check("1", "768 CTAs, 32 cols, late relinquish: 0 overlapping same-SM pairs and 0 nonzero addresses; early: 1,620 and 620",
       "probe_grid768W1000.csv")
def _():
    late, early = probe_768("LATE_RELINQUISH"), probe_768("EARLY_RELINQUISH")
    equal((len(late), len(early)), (768, 768))
    pl, _ = same_sm_overlaps(late)
    pe, _ = same_sm_overlaps(early)
    nl = sum(int(r["addr"], 16) != 0 for r in late)
    ne = sum(int(r["addr"], 16) != 0 for r in early)
    equal((pl, nl, pe, ne), (0, 0, 1620, 620))
    return f"late {pl} pairs / {nl} nonzero; early {pe} pairs / {ne} nonzero"


@check("1", "SPLIT_SLEEP: the next CTA starts a few hundred ns after the previous one relinquishes "
            "(the post's 256-288 ns is the faster SM group; the slower group is 320-384 ns)", "probe_grid768W1000.csv")
def _():
    per = collections.defaultdict(list)
    for r in rows(DATA / "probe_grid768W1000.csv"):
        if r["variant"] == "SPLIT_SLEEP" and r["ncols"] == "32":
            per[(r["rep"], r["smid"])].append((int(r["t_pre"]), int(r["t_rel"])))
    by_sm = collections.defaultdict(list)
    for (_, sm), v in per.items():
        v.sort()
        by_sm[sm] += [b[0] - a[1] for a, b in zip(v, v[1:])]
    fast = [g for v in by_sm.values() if med(v) <= 300 for g in v]
    slow = [g for v in by_sm.values() if med(v) > 300 for g in v]
    fc, sc = collections.Counter(fast), collections.Counter(slow)
    equal(fc.most_common(1)[0][0], 256); equal(sc.most_common(1)[0][0], 352)
    assert max(slow) < 1000 and max(fast) <= 288, (max(fast), max(slow))
    return f"faster SMs {sorted(fc)} ns (mode 256), slower SMs {sorted(sc)} ns (mode 352); the first CTA still had ~1 ms to sleep"


@check("1", "1,480 CTAs x 1 ms: plain 1,000 us, dormant 10,009 us, occupancy API 32 vs 1",
       "probe_grid1480W1000.csv")
def _():
    g = by("probe_grid1480W1000.csv", "variant", "rep", where=lambda r: r["variant"] in ("NO_TCGEN05_PLAIN", "NO_TCGEN05_DORMANT"))
    span = {}
    for (v, rep), rs in g.items():
        span.setdefault(v, []).append((max(int(r["t_exit"]) for r in rs) - min(int(r["t_pre"]) for r in rs)) / 1e3)
    p, d = med(span["NO_TCGEN05_PLAIN"]), med(span["NO_TCGEN05_DORMANT"])
    close(p, 1000, 2); close(d, 10009, 2)
    return f"plain {p:.1f} us, dormant {d:.1f} us"


@check("1", "4,736 CTAs: dormant + relinquish has occupancy API 1 yet 32 live CTAs per SM", "followup_20261213/probe_grid4736W1000.csv.gz")
def _():
    recs = [r for r in rows(PROBE_4736) if r["variant"] == "DORMANT_RELINQUISH" and r["rep"] == "0"]
    _, peak = same_sm_overlaps(recs)
    log = (DATA / "followup_20261213/probe_grid4736W1000_stdout.log").read_text()
    line = next(l for l in log.splitlines() if "DORMANT_RELINQUISH" in l and "occ" in l)
    assert "occ=1" in line.replace(" ", "") or "occ_limit=1" in line.replace(" ", ""), line
    return equal(peak, 32)


# ====================================================================== 2. Where did the permit come from?
@check("2", "isolation matrix: VRC 0x80 <=> 1 CTA/SM across six kernel variants", "section2/isolation_matrix.csv")
def _():
    out = {}
    for r in rows(DATA / "section2/isolation_matrix.csv"):
        want = "1" if r["VRC_CTA_INIT_COUNT"] == "0x80" else "32"
        equal(r["occ_api"], want)
        out[r["variant"]] = r["occ_api"]
    return out


@check("2", "Sidenote [5]: two copies, six binaries; only the Mercury copy changes occupancy and runtime", "patch_results.csv")
def _():
    g = by("patch_results.csv", "id")
    want = {"P0_orig_plain": (32, 1.000), "P1a_plain_sass0x80": (32, 1.000), "P1b_plain_merc0x80": (1, 10.005),
            "P0_orig_dormant": (1, 10.009), "P2_dormant_0x00": (32, 1.001)}
    got = {}
    for k, (occ, ms) in want.items():
        equal({int(r["occ_api"]) for r in g[k]}, {occ})
        got[k] = close(med(float(r["span_us"]) for r in g[k]) / 1e3, ms, 0.0015)
    return {k: f"{v:.3f} ms" for k, v in got.items()}


@check("2", "Sidenote [5]: dormant with only its ordinary copy patched to 0x00 stays at 1 CTA/SM, 10.009 ms",
       "followup_20261213/followup_caps.csv")
def _():
    g = by("followup_20261213/followup_caps.csv", "id")
    info = g["F_dormant_info0x00"]
    merc = g["F_dormant_merc0x00"]
    equal({r["occ_api"] for r in info}, {"1"}); equal({r["occ_api"] for r in merc}, {"32"})
    return f"info-only {med(float(r['span_us']) for r in info):.1f} us, merc-only {med(float(r['span_us']) for r in merc):.1f} us"


@check("2", "pool = 128: 0x40 -> 2, 0x41 -> 1, 0x2A (42) -> 3, 0x2B (43) -> 2", "part2/pool_lock.csv")
def _():
    g = by("part2/pool_lock.csv", "vrc_hex")
    want = {"0x2a": 3, "0x2b": 2, "0x40": 2, "0x80": 1}
    for h, cap in want.items():
        equal({int(r["occ_api"]) for r in g[h]} | {int(r["max_live_per_sm"]) for r in g[h]}, {cap})
    s48 = med(float(r["span_us"]) for r in by("timing_confirm_20261213/pool_lock.csv", "vrc_hex")["0x30"])
    s49 = med(float(r["span_us"]) for r in by("timing_confirm_20261213/pool_lock.csv", "vrc_hex")["0x31"])
    p = by("patch_results.csv", "id")
    equal({r["occ_api"] for r in p["P4b_plain_0x41"]}, {"1"})
    return f"42->3, 43->2, 64->2, 65->1; A48 alone {s48:.1f} us, A49 alone {s49:.1f} us"


@check("2", "QMD: VIRTUAL_RESOURCE_COUNT in word 37 and FREE_CTA_SLOTS_EMPTY_SM 32/8/2/2/1 for 0x00/0x10/0x30/0x31/0x80",
       "qmd_20261227/qmd_vrc_probe_b200.log")
def _():
    log = (DATA / "qmd_20261227/qmd_vrc_probe_b200.log").read_text()
    for v, slots in (("0x00", 32), ("0x10", 8), ("0x30", 2), ("0x31", 2), ("0x80", 1)):
        lines = [l for l in log.splitlines() if l.strip().startswith(f"VRC_{v}#0") and "QMDv4.1" in l]
        assert len(lines) >= 2, v  # direct launch and CUDA Graph
        for l in lines:
            assert f"free_slots={slots:2d}" in l and f"VRC={v} (exp {v}) OK" in l and "regs=18" in l and "smem=1024B" in l, l
    assert "dw[37] (+0x94): 0x08120001 -> 0x08128001" in log and "dw[35] (+0x8c): 0x02030000 -> 0x00130000" in log
    assert "0x08123001 -> 0x08123101" in log
    assert log.count("0 differing bytes") == 5
    return "word 37 = 08 12 VRC 01; word 35 carries slot count; 5/5 VRAM LDG SASS 0-byte diffs (direct & graph)"


@check("2", "48 vs 49 across two streams: B overlaps A on 148 / 0 / 148 SMs (A48+B32, A49+B32, A49+B0)",
       "timing_confirm_20261213/pool_knife_edge.csv")
def _():
    g = by("timing_confirm_20261213/pool_knife_edge.csv", "scenario")
    out = {}
    for sc, want, gap in (("A48_x2_plus_B32", 148, -3498), ("A49_x2_plus_B32", 0, 0.3), ("A49_x2_plus_B00", 148, -3498)):
        equal({int(r["b_coresident"]) for r in g[sc]}, {want})
        equal({int(r["a_sms_full2"]) for r in g[sc]}, {148})
        out[sc] = close(med(float(r["med_Bpre_minus_Aend_us"]) for r in g[sc]), gap, 1.0 if gap < 0 else 0.15)
    return {k: f"{v:+.1f} us" for k, v in out.items()}


@check("2", "cta_group::2 dormant: only CTA 0 relinquishes 6,005.7 us; both relinquish 1,003.0 us", "cta2_results.csv")
def _():
    g = by("cta2_results.csv", "variant")
    a = close(med(float(r["span_us"]) for r in g["TMEM2_DORMANT_REL_CTA0"]), 6005.7, 0.6)
    b = close(med(float(r["span_us"]) for r in g["TMEM2_DORMANT_REL_BOTH"]), 1003.0, 0.6)
    return f"{a:.1f} us vs {b:.1f} us"


@check("2", "half a pair (X11): second kernel overlaps on all 148, all on the 74 rank-0 SMs, none on rank-1", "cta2x_20261229/cta2x_results.csv")
def _():
    g = by("cta2x_20261229/cta2x_results.csv", "scenario")
    for r in g["X11_2CTA_RELCTA0_vs_1CTA_DORMANT"]:
        equal((int(r["a_rank0_sms"]), int(r["a_rank1_sms"]), int(r["b_coresident"]),
               int(r["b_cores_on_rank0_sms"]), int(r["b_cores_on_rank1_sms"])), (74, 74, 148, 148, 0))
    table = {"X5_1CTA_HOLDER_vs_2CTA_DORMANT": 0, "X6_1CTA_REL_vs_2CTA_DORMANT": 148, "X7_1CTA_HOLDER_vs_2CTA_PLAIN": 148,
             "X8_2CTA_HOLDER_vs_1CTA_DORMANT": 0, "X9_2CTA_RELBOTH_vs_1CTA_DORMANT": 148, "X10_2CTA_HOLDER_vs_1CTA_PLAIN": 148}
    for sc, want in table.items():
        equal({int(r["b_coresident"]) for r in g[sc]}, {want})
    return "X11 148/148 on rank-0 SMs; X5-X10 = 0,148,148 / 0,148,148"


# ====================================================================== 3. So just relinquish early?
def cliff(path="perf_cliff_summary.csv"):
    return by(path, "variant", "ncols", "blocks_per_sm", "work_us")


@check("3", "admission cost: extra time of dormant+relinquish over plain at 8/12/14/15/16 CTAs/SM, W = 50 and 5 us",
       "perf_cliff_summary.csv", "timing_confirm_20261213/perf_cliff_summary.csv")
def _():
    want50 = {8: 3.42, 12: 5.25, 14: 6.27, 15: 6.72, 16: 7.10}
    want5 = {8: 3.46, 12: 5.25, 14: 6.27, 15: 6.69, 16: 7.07}
    out = {}
    for path in ("perf_cliff_summary.csv", "timing_confirm_20261213/perf_cliff_summary.csv"):
        g = cliff(path)
        for w, want in ((50, want50), (5, want5)):
            for b, x in want.items():
                p = med(float(r["span_us"]) for r in g[("NO_TCGEN05", "0", str(b), str(w))])
                d = med(float(r["span_us"]) for r in g[("DORMANT_RELINQUISH", "0", str(b), str(w))])
                out[(path[:6], w, b)] = close(d - p, x, 0.2)
    return f"16/SM: +{out[('perf_c', 50, 16)]:.2f} us at 50 us, +{out[('perf_c', 5, 16)]:.2f} us at 5 us"


@check("3", "512 columns with 448: 12/SM -> 57.4 us, 14/SM -> 100.6 us (EARLY_32, W = 50 us)", "perf_cliff_summary.csv")
def _():
    g = cliff()
    a = close(med(float(r["span_us"]) for r in g[("EARLY_32", "32", "12", "50")]), 57.4, 0.1)
    b = close(med(float(r["span_us"]) for r in g[("EARLY_32", "32", "14", "50")]), 100.6, 0.1)
    return f"{a:.1f} us -> {b:.1f} us"


def cliff_ctas(path, variant, bps, work, rep="0"):
    per = collections.defaultdict(list)
    for r in rows(DATA / path):
        if r["variant"] == variant and r["blocks_per_sm"] == bps and r["work_us"] == work and r["rep"] == rep:
            per[int(r["smid"])].append(r)
    return per


@check("3", "2,072 CTAs: 78 SMs got 12, 54 got 16, 16 got 17; SM 0's 17th CTA waited 42,208 ns", "perf_cliff_ctas_14_15_16.csv")
def _():
    per = cliff_ctas("perf_cliff_ctas_14_15_16.csv", "EARLY_32", "14", "50")
    hist = collections.Counter(len(v) for v in per.values())
    equal(dict(sorted(hist.items())), {12: 78, 16: 54, 17: 16})
    sm0 = sorted(per[0], key=lambda r: int(r["t_pre"]))
    t = [(int(r["t_pre"]), int(r["t_alloc"]), int(r["t_exit"])) for r in sm0]
    t0 = min(int(r["t_pre"]) for v in per.values() for r in v)
    first, seventeenth = [tuple(x - t0 for x in t[0]), tuple(x - t0 for x in t[16])]
    equal(first, (32, 192, 50304)); equal(seventeenth, (8256, 50464, 100576))
    return f"first CTA {first}, seventeenth {seventeenth} ns"


@check("3", "another B200: 100.6 / 58.4 / 100.5 us; one SM with 17 CTAs, one CTA over 1 us at the allocator",
       "timing_confirm_20261213/perf_cliff_summary.csv", "timing_confirm_20261213/perf_cliff_ctas_14_15_16.csv")
def _():
    rs = sorted(cliff("timing_confirm_20261213/perf_cliff_summary.csv")[("EARLY_32", "32", "14", "50")], key=lambda r: r["rep"])
    spans = [round(float(r["span_us"]), 1) for r in rs]
    equal(spans, [100.6, 58.4, 100.5])
    equal([(int(r["max_ctas_per_sm"]), int(r["blocked_gt1us"])) for r in rs], [(17, 1), (16, 0), (17, 1)])
    per = cliff_ctas("timing_confirm_20261213/perf_cliff_ctas_14_15_16.csv", "EARLY_32", "14", "50")
    equal(dict(sorted(collections.Counter(len(v) for v in per.values()).items())), {11: 1, 12: 73, 16: 73, 17: 1})
    return spans


@check("3", "longest allocator wait at 14/SM: 0.19 / 2.27 / 12.32 / 42.34 us at W = 5 / 10 / 20 / 50 us (per-CTA trace, rep 0)",
       "perf_cliff_ctas_14_15_16.csv")
def _():
    # From the per-CTA timestamps, subtracted as integers. (The summary CSV's max_alloc_wait_us column was
    # computed in float64 and carries up to 0.256 us of rounding; see data/README.md.)
    m = collections.defaultdict(int)
    for r in rows(DATA / "perf_cliff_ctas_14_15_16.csv"):
        if r["variant"] == "EARLY_32" and r["blocks_per_sm"] == "14" and r["rep"] == "0":
            m[int(r["work_us"])] = max(m[int(r["work_us"])], int(r["t_alloc"]) - int(r["t_pre"]))
    equal({w: m[w] for w in (5, 10, 20, 50)}, {5: 192, 10: 2272, 20: 12320, 50: 42336})
    return {w: m[w] / 1e3 for w in (5, 10, 20, 50)}


def probe4736():
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows(PROBE_4736):
        if r["rep"] == "0":
            per[(r["variant"], int(r["ncols"]))][int(r["smid"])].append(r)
    return per


@check("3", "4,736 CTAs: peak live = floor(512/N) + 1 = 17/9/5/3/2; spans 3/5/9/16/32 ms; 33/31 split except at 256 and 512",
       "followup_20261213/probe_grid4736W1000.csv.gz")
def _():
    per = probe4736()
    out = []
    for n, live_want, ms_want, split in ((32, 17, 3, {31, 33}), (64, 9, 5, {31, 33}), (128, 5, 9, {31, 33}),
                                          (256, 3, 16, {32}), (512, 2, 32, {32})):
        d = per[("EARLY_RELINQUISH", n)]
        recs = [r for v in d.values() for r in v]
        _, peak = same_sm_overlaps(recs)
        span = (max(int(r["t_exit"]) for r in recs) - min(int(r["t_pre"]) for r in recs)) / 1e6
        counts = collections.Counter(len(v) for v in d.values())
        equal(peak, live_want); close(span, ms_want, 0.02); equal(set(counts), split)
        if split != {32}:
            equal(counts, collections.Counter({31: 74, 33: 74}))
        out.append(f"{n}:{peak}/{span:.2f}ms")
    return " ".join(out)


@check("3", "4,736 CTAs: plain 1,000.7 us, relinquish-only 1,000.7 us, dormant + relinquish 1,018.7 us",
       "followup_20261213/probe_grid4736W1000_stdout.log")
def _():
    log = (DATA / "followup_20261213/probe_grid4736W1000_stdout.log").read_text().splitlines()
    def span(variant):
        xs = [float(l.split("span=")[1].split()[0]) for l in log if f" {variant} " in f" {l} " and "span=" in l and "ncols=0" in l.replace(" ", "")]
        return med(xs)
    a, b, c = span("NO_TCGEN05_PLAIN"), span("RELINQUISH_ONLY"), span("DORMANT_RELINQUISH")
    close(a, 1000.7, 0.2); close(b, 1000.7, 0.2); close(c, 1018.7, 0.3)
    return f"{a} / {b} / {c} us"


@check("3", "die map without admission data: 74/74, near <= 1,874 cycles, far >= 2,690 (816-cycle gap); matches the admission groups",
       "cliff_lab_20261213/die_map.csv", "cliff_lab_20261213/cliff_ctas.csv.gz")
def _():
    m = list(rows(DATA / "cliff_lab_20261213/die_map.csv"))
    equal(collections.Counter(r["die"] for r in m), collections.Counter({"0": 74, "1": 74}))
    # Each SM is near exactly one of the two anchors.
    near, far = [], []
    for r in m:
        for col in ("rtt_anchorA_clk", "rtt_anchorB_clk"):
            x = float(r[col])
            if x > 0:
                (near if x < 2400 else far).append(x)
    lo, hi = max(near), min(far)
    close(lo, 1874, 1); close(hi, 2690, 1)
    # Admission groups from the same process, drawn independently: per-SM median interval between the first
    # CTA arrivals of the dormant + relinquish kernel (16/SM, W = 50 us).
    arr = collections.defaultdict(list)
    for r in rows(DATA / "cliff_lab_20261213/cliff_ctas.csv.gz"):
        if r["variant"] == "DORMANT_RELINQUISH" and r["bps"] == "16" and r["work_us"] == "50":
            arr[int(r["smid"])].append(int(r["t_pre_ns"]))
    iv = {s: med(b - a for a, b in zip(sorted(v)[:9], sorted(v)[1:9])) for s, v in arr.items()}
    fast_adm = {s for s, x in iv.items() if x < 480}
    fast_map = {int(r["smid"]) for r in m if r["die"] == "1"}
    equal((len(fast_adm), fast_adm == fast_map), (74, True))
    return f"longest near {lo:.0f}, shortest far {hi:.0f} cycles, gap {hi - lo:.0f}; 148/148 SMs agree with the admission groups"


@check("3", "die maps on the 70/78 GPUs: gaps of 894 and 880 cycles", "sdepth_20261230/die_map.csv", "hold_20261230/die_map.csv")
def _():
    out = []
    for p, want in (("sdepth_20261230/die_map.csv", 894), ("hold_20261230/die_map.csv", 880)):
        m = list(rows(DATA / p))
        equal(sorted(collections.Counter(r["die"] for r in m).values()), [70, 78])
        xs = [float(r[c]) for r in m for c in ("rtt_anchorA_clk", "rtt_anchorB_clk") if float(r[c]) > 0]
        gap = min(x for x in xs if x > 2400) - max(x for x in xs if x < 2400)
        out.append(close(gap, want, 1))
    return out


@check("3", "release -> next admission: 680 vs 1,085 cycles (405 apart) at the same ~1.96 GHz clock", "part2/cadence_summary.csv")
def _():
    r = next(r for r in rows(DATA / "part2/cadence_summary.csv")
             if r["clock_state"] == "hot_boost" and r["variant"] == "EARLY_32_G1480" and r["rep"] == "0")
    f, s = float(r["fast_wait_clk"]), float(r["slow_wait_clk"])
    equal((f, s), (680.0, 1085.0))
    close(float(r["fast_mhz"]), 1960, 5); close(float(r["slow_mhz"]), 1963, 5)
    return f"{f:.0f} / {s:.0f} cycles; {r['fast_mhz']} / {r['slow_mhz']} MHz"


@check("3", "vec_add 2^28: 1,024-thread grid-stride 506 vs 503 us; 256-thread 507 / 1,157 / 510; flat 450 / 2,598 / 1,219",
       "cliff_lab_20261213/first_run/vecadd_shapes.csv")
def _():
    t = {(r["shape"], r["gate"]): float(r["ms"]) * 1e3 for r in rows(DATA / "cliff_lab_20261213/first_run/vecadd_shapes.csv") if r["log2n"] == "28"}
    want = {("gs_1024x2", "0"): 506, ("gs_1024x2", "1"): 503, ("gs_256x8", "0"): 507, ("gs_256x8", "1"): 1157,
            ("gs_256x8", "2"): 510, ("flat_256", "0"): 450, ("flat_256", "1"): 2598, ("flat_256", "2"): 1219}
    for k, v in want.items():
        close(t[k], v, 1)
    return {f"{a}/gate{b}": round(t[(a, b)]) for a, b in want}


@check("3", "admission interval, 256 threads: 688 ns (every warp relinquishes) vs 470 ns (warp 0 only)", "admit_20261231/admit_summary.csv")
def _():
    g = collections.defaultdict(list)
    for r in rows(DATA / "admit_20261231/admit_summary.csv"):
        g[(r["kernel"], r["threads"], r["gate"])].append(r)
    # Effective interval: 148 / sum(1 / per-SM median), median over reps (computed by the lab, column below).
    col = next(c for c in g[("EMPTY", "256", "2")][0] if "eff" in c and "ns" in c)
    a = close(med(float(r[col]) for r in g[("EMPTY", "256", "2")]), 688, 2)
    b = close(med(float(r[col]) for r in g[("EMPTY", "256", "3")]), 470, 2)
    return f"{a:.0f} ns vs {b:.0f} ns"


@check("3", "sidenote [11], vec_add 2^28 at 512 threads: plain 451, every warp relinquishes 1,154, first warp only 523 us",
       "admit_20261231/admit_timed.csv")
def _():
    # gate: 0 = plain, 2 = every warp relinquishes, 3 = warp 0 only (see src/admit_lab.cu).
    t = {r["gate"]: float(r["ms"]) * 1e3 for r in rows(DATA / "admit_20261231/admit_timed.csv")
         if r["threads"] == "512" and r["log2n"] == "28"}
    got = [close(t[g], want, 0.6) for g, want in (("0", 451), ("2", 1154), ("3", 523))]
    return " / ".join(f"{x:.1f}" for x in got) + " us"


@check("3", "final vec_add table (one run, median of 3): grid-stride 509 / 509, flat 451 / 849 us",
       "admit_20261231/gsctl/admit_gsctl.csv")
def _():
    g = collections.defaultdict(list)
    for r in rows(DATA / "admit_20261231/gsctl/admit_gsctl.csv"):
        g[(r["shape"], r["gate"])].append(float(r["ms"]) * 1e3)
    out = {k: med(v) for k, v in g.items()}
    for k, want in ((("gs_256x8", "0"), 509), (("gs_256x8", "3"), 509), (("flat_256", "0"), 451), (("flat_256", "3"), 849)):
        close(out[k], want, 1)
    return {f"{a}/gate{b}": round(v) for (a, b), v in sorted(out.items())}


# ====================================================================== 4. What do real kernels do?
def audit():
    return [r for r in rows(DATA / "audit/static_prebuilt_20261026_all.csv.gz") if int(r["n_alloc"]) > 0]


@check("4", "2,599 kernel instances with an allocation, all VRC 0x80; 2,472 relinquish, 127 don't", "audit/static_prebuilt_20261026_all.csv.gz")
def _():
    a = audit()
    equal(len(a), 2599)
    equal({r["vrc"] for r in a}, {"0x80"})
    rel = sum(int(r["n_relinquish"]) > 0 for r in a)
    equal((rel, len(a) - rel), (2472, 127))
    equal(len({r["kernel"] for r in a}), 2257)
    return f"{len(a)} instances, {rel} relinquish, {len(a) - rel} keep the permit"


@check("4", "targets 2,123/317/116/43; columns 80/8/5/69/2,437; cta_group 1,535/1,064; MMA-before-relinquish 2,224 vs 248",
       "audit/static_prebuilt_20261026_all.csv.gz")
def _():
    a = audit()
    arch = collections.Counter(r["arch"] for r in a)
    cols = collections.Counter(int(r["ncols"]) for r in a)
    grp = collections.Counter(r["cta_group"] for r in a)
    rel = [r for r in a if int(r["n_relinquish"]) > 0]
    mb = collections.Counter("1" if int(r["mma_before_relinquish"]) > 0 else "0" for r in rel)
    equal(dict(arch), {"sm_100a": 2123, "sm_100": 317, "sm_103": 116, "sm_103a": 43} | {k: v for k, v in arch.items() if k not in ("sm_100a", "sm_100", "sm_103", "sm_103a")})
    equal(dict(sorted(cols.items())), {32: 80, 64: 8, 128: 5, 256: 69, 512: 2437})
    equal(dict(grp), {"1": 1535, "2": 1064})
    equal((mb["1"], mb["0"]), (2224, 248))
    keep = [r for r in a if int(r["n_relinquish"]) == 0]
    equal(collections.Counter(int(r["ncols"]) for r in keep), collections.Counter({512: 100, 256: 27}))
    return f"arch {dict(arch)}"


@check("4", "JIT scan (DeepGEMM + cuBLAS, kept separately): 117 flagged instances with VRC 0x80 and no relinquish",
       "audit/jit_deepgemm_cublas_20261026_flagged.csv")
def _():
    j = list(rows(DATA / "audit/jit_deepgemm_cublas_20261026_flagged.csv"))
    equal(len(j), 117)
    equal({r["vrc"] for r in j}, {"0x80"}); equal({r["n_relinquish"] for r in j}, {"0"})
    return len(j)


# ====================================================================== 5. The work before the allocator
def pdl():
    return by("timing_confirm_20261213/pdl_results.csv", "scenario")


@check("5", "PDL, 1 warp, A holds 200 us: B overlaps on 0 / 0 / 148 / 148 SMs; arrival +0.9 / +0.9 / -197.6 / -196.8 us; past the wait +1.4",
       "timing_confirm_20261213/pdl_results.csv")
def _():
    g = pdl()
    out = {}
    for sc, n, pre, post in (("NOREL512_to_TCGEN05_PDL", 0, 0.9, 1.4), ("NOREL32_to_TCGEN05_PDL", 0, 0.9, 1.4),
                             ("EARLYREL512_to_TCGEN05_PDL", 148, -197.6, 1.4), ("NOREL512_to_PLAIN_PDL", 148, -196.8, 1.4)):
        equal({int(r["b_coresident"]) for r in g[sc]}, {n})
        a = close(med(float(r["med_Bpre_minus_Aend_us"]) for r in g[sc]), pre, 0.06)
        b = close(med(float(r["med_Bwait_minus_Aend_us"]) for r in g[sc]), post, 0.1)
        out[sc] = f"{n}/148 {a:+.1f} {b:+.1f}"
    return out


@check("5", "PDL control without tcgen05: off 0/148 at +1.4 us, on 148/148 at -197.2 us", "timing_confirm_20261213/pdl_results.csv")
def _():
    g = pdl()
    off, on = g["PLAIN_to_PLAIN_PDL_OFF"], g["PLAIN_to_PLAIN_PDL_ON"]
    equal({int(r["b_coresident"]) for r in off}, {0}); equal({int(r["b_coresident"]) for r in on}, {148})
    a = close(med(float(r["med_Bpre_minus_Aend_us"]) for r in off), 1.4, 0.06)
    b = close(med(float(r["med_Bpre_minus_Aend_us"]) for r in on), -197.2, 0.1)
    return f"{a:+.2f} / {b:+.2f} us"


@check("5", "48 vs 49 in one stream under PDL: 148/148 at -197.0 us vs 0/148 at +0.4 us", "timing_confirm_20261213/pdl_results.csv")
def _():
    g = pdl()
    a, b = g["KNIFE_PDL_A48_x2_to_B32"], g["KNIFE_PDL_A49_x2_to_B32"]
    equal({int(r["b_coresident"]) for r in a}, {148}); equal({int(r["b_coresident"]) for r in b}, {0})
    equal({int(r["a_max_live"]) for r in a + b}, {2})
    x = close(med(float(r["med_Bpre_minus_Aend_us"]) for r in a), -197.0, 0.1)
    y = close(med(float(r["med_Bpre_minus_Aend_us"]) for r in b), 0.4, 0.1)
    return f"{x:+.1f} / {y:+.1f} us"


# ====================================================================== Epilogue
@check("E", "cap at 8 CTAs/SM: VRC byte lets 592/592 dependent CTAs in; dummy shared memory lets 0/592 in",
       "b1b2_20261231/b1b2_vs_vrc_reps_rev2.csv")
def _():
    g = by("b1b2_20261231/b1b2_vs_vrc_reps_rev2.csv", "arm")
    vrc = next(k for k in g if k.startswith("M_") and "vrc" in k.lower() and "cap8" in k.lower())
    pad = next(k for k in g if k.startswith("M_") and "pad" in k.lower() and "cap8" in k.lower())
    equal({(int(r["a_max_per_sm"]), int(r["b_coresident"])) for r in g[vrc]}, {(8, 592)})
    equal({(int(r["a_max_per_sm"]), int(r["b_coresident"])) for r in g[pad]}, {(8, 0)})
    return f"{vrc}: 592/592, {pad}: 0/592"


@check("E", "sidenote [1], 2,368 CTAs: uncapped 16/SM, 200.6 us, 0/592, first dependent 200.9 us; "
            "VRC = 16 (8/SM) 401.6 us, 592/592, 202.3 us", "timing_confirm_20261213/pdl_results.csv")
def _():
    g = pdl()
    u, v = g["STARVE_UNCAPPED_A16_to_B00"], g["MW_CAPPED_A8_2W_to_B00"]
    equal({(int(r["ga"]), int(r["a_max_live"]), int(r["b_coresident"])) for r in u}, {(2368, 16, 0)})
    equal({(int(r["ga"]), int(r["a_max_live"]), int(r["b_coresident"])) for r in v}, {(2368, 8, 592)})
    a = close(med(float(r["a_span_us"]) for r in u), 200.6, 0.05)
    b = close(med(float(r["a_span_us"]) for r in v), 401.6, 0.05)
    c = close(med(float(r["b_first_start_us"]) for r in u), 200.9, 0.05)
    d = close(med(float(r["b_first_start_us"]) for r in v), 202.3, 0.05)
    return f"uncapped {a:.1f} us (dependent at {c:.1f}); VRC 16 {b:.1f} us (dependent at {d:.1f})"


@check("E", "sidenote [2], carveout 8 + 3 KiB pad: 32 KiB SMEM config, 4 KiB/CTA (1 KiB driver-reserved), 8 CTAs/SM",
       "part2/u3_ncu.csv", "part2/u3_carveout.csv")
def _():
    import csv as _csv
    carv = by("part2/u3_carveout.csv", "tag")["c8_3K"][0]
    equal((int(carv["carveout_req"]), int(carv["s_pad_bytes"]), int(carv["occ_api"]), int(carv["max_live_per_sm"])),
          (8, 3072, 8, 8))
    lines = [l for l in (DATA / "part2/u3_ncu.csv").read_text().splitlines() if not l.startswith("==")]
    m = {r["Metric Name"]: int(r["Metric Value"]) for r in _csv.DictReader(lines) if r["ID"] == "20"}
    equal((m["launch__shared_mem_config_size"], m["launch__shared_mem_per_block_allocated"],
           m["launch__shared_mem_per_block_driver"], m["launch__occupancy_limit_shared_mem"]),
          (32768, 4096, 1024, 8))
    return "c8_3K (ncu ID 20): 32768 B config, 4096 B/CTA (1024 B driver), 8 CTAs/SM"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("-k", default="", help="only sections starting with this")
    a = ap.parse_args()
    failed = 0
    n = 0
    for section, claim, files, fn in CHECKS:
        if not section.startswith(a.k):
            continue
        n += 1
        try:
            got = fn()
            print(f"PASS  §{section}  {claim}")
            if a.verbose:
                print(f"        -> {got}   [{', '.join(files)}]")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  §{section}  {claim}\n        {type(e).__name__}: {e}   [{', '.join(files)}]")
    print(f"\n{n - failed}/{n} checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
