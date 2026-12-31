#!/usr/bin/env python3
"""tmem_audit.py — static TMEM-permit audit of sm_10x CUDA binaries (.cubin, .so, .fatbin).

usage: tmem_audit.py <files or dirs>... [-o audit.csv] [-j N] [--all]

Every kernel (one `Function : <mangled>` section of `cuobjdump -sass`, matched with its
`.nv.info.<mangled>` block from `cuobjdump -elf`) gets one CSV row. Analysis is per kernel,
never per file; a cubin may hold many kernels.

Columns
  file        input path given on the command line (.cubin, or the .so/.fatbin it came from)
  cubin       basename of the cubin actually disassembled
  arch        sm_100a / sm_103a ... from the harvested file name (`<sha>__<arch>__<origin>.cubin`),
              else from the ELF header (`sm=100a`); the `-sass` text header is not relied on
  kernel      demangled name (cu++filt) when available, else the mangled name;
              `mangled` always holds the raw mangled name
  vrc         EIATTR_VRC_CTA_INIT_COUNT (0x80 = kernel charged one TMEM alloc permit), or "absent",
              from `.nv.info.<kernel>` (the copy `cuobjdump -elf` prints)
  vrc_merc    the same attribute read directly from `.nv.merc.nv.info.<kernel>`, the copy the
              driver honours when a Capsule Mercury image is present; "absent" if that section has
              no such record, "n/a" if the cubin has no merc section or cannot be parsed
  cta_group   "2" if any UTCATOMSWS carries a .2CTA. infix, "1" if it allocates without it, else ""
  ncols       TMEM columns requested (UMOV immediate feeding FIND_AND_SET x 32); "|"-joined if several
  n_alloc     UTCATOMSWS[.2CTA].FIND_AND_SET[.ALIGN] sites (tcgen05.alloc; the retry spin makes 2 per alloc)
  n_dealloc   UTCATOMSWS[.2CTA].AND sites (tcgen05.dealloc)
  n_relinquish UVIRTCOUNT.DEALLOC[.SMPOOL] sites (tcgen05.relinquish_alloc_permit)
  n_mma       UTC*MMA sites (UTCHMMA / UTCQMMA / ..., with or without .2CTA)
  n_exit, n_call   EXIT and CALL sites (an alloc hidden in a non-inlined callee is not seen here)
  alloc_off / relinq_off   lowest address of the first alloc / relinquish
  mma_before_relinquish    MMAs whose address lies between the last alloc and the first relinquish
  ops         mnemonics of the permit ops seen (UTCATOMSWS.*, UVIRTCOUNT.*); mma_ops: MMA mnemonics
  flags       ";"-joined, see below; empty = nothing suspicious

Flags
  NO_RELINQUISH(held_until_exit)   alloc present, no UVIRTCOUNT.DEALLOC: the permit is held until
                                   the CTA exits. This is the primary finding of the audit.
  MMA_BEFORE_RELINQUISH=<n>        n MMA instructions sit, in ADDRESS order, between the last alloc
                                   and the first relinquish. Address order is not execution order in
                                   warp-specialized kernels (the MMA warp's code may simply follow the
                                   alloc warp's code), so this is a hint: INSPECT MANUALLY.
  RELINQUISH_ADDR_BEFORE_ALLOC     first relinquish sits below the last alloc in address order, so
                                   mma_before_relinquish cannot be computed: inspect manually.
  CHARGED_WITHOUT_ALLOC            VRC-charged, or dealloc/relinquish present, but no alloc seen
                                   (possible alloc in a callee, or an unknown alloc spelling).
  TMEM_OPS_BUT_UNCHARGED?          alloc/dealloc present but VRC is 0/absent.
  UNUSUAL_VRC=<v>                  VRC other than 0x80.
  RELINQUISH_SITES=<n>             more than one relinquish site.
  VRC_COPIES_DIFFER                .nv.info and .nv.merc.nv.info disagree (e.g. a patched cubin);
                                   the merc value is the one that governs residency.

Interpreting MMA_BEFORE_RELINQUISH: a late relinquish only matters if another CTA could use
the freed permit. Persistent CUTLASS kernels that allocate the full 512 columns (ncols=512)
gain nothing from an early release: a second CTA would just become resident and spin in
alloc while holding its own permit. The case that matters is PDL / back-to-back TMEM kernels,
where the next kernel's CTAs cannot co-reside until the relinquish, and that is a measurement
question, not a static one. Treat n>0 as "read the source", not as a bug.

Parallelism: files are audited in a ProcessPoolExecutor (-j, default $AUDIT_JOBS or 8). Each
file costs one or two cuobjdump subprocesses plus a pure-python regex pass over the SASS,
which for large CUTLASS cubins (10^5+ lines, dozens of kernels) is comparable to the cuobjdump
time and would be serialized by the GIL in a thread pool. -j 1 runs inline (no pool). Output
order is deterministic (sorted by file name); the CSV is written by the main process; a
failing file is logged to stderr as `# error ...` and skipped.
"""
import argparse, csv, glob, os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nvinfo_patch  # noqa: E402  (ELF section / nv.info record parser)
from concurrent.futures import ProcessPoolExecutor

# ---------------------------------------------------------------- SASS patterns
PRED    = re.compile(r"^@!?U?P[T0-9]+\s+")                          # @P0 / @!UP1 / @UPT
ALLOC   = re.compile(r"\bUTCATOMSWS\.(?:\w+\.)*FIND_AND_SET\b")     # .2CTA. / .ALIGN tolerated
DEALLOC = re.compile(r"\bUTCATOMSWS\.(?:\w+\.)*AND\b")              # '.AND', not '_AND_SET'
RELQ    = re.compile(r"\bUVIRTCOUNT\.DEALLOC\b")                    # UVIRTCOUNT.DEALLOC[.SMPOOL]
MMA     = re.compile(r"\bUTC\w*MMA\b")                              # UTCHMMA / UTCQMMA / ...
EXIT    = re.compile(r"\bEXIT\b")
CALL    = re.compile(r"\bCALL(?:\.\w+)*\b")
INS     = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")           # /*0100*/  <text> ;  /* enc */
FUNC    = re.compile(r"^\s*(?:Function\s*:\s*(\S+)|\.text\.(\S+?):)\s*$")   # cuobjdump | nvdisasm
ALLOC_SRC = re.compile(r"FIND_AND_SET\S*\s+\S+,\s*(UR\d+)")         # ... UP0, UR6, UR6 -> UR6
NVINFO  = re.compile(r"^\s*\.nv\.info\.(\S+)\s*$")                  # body block header (not the section table)
ELF_SM  = re.compile(r"\bsm=(\d+[a-z]*)")
NAME_ARCH = re.compile(r"__(sm_\d+[a-z]*)__")

COLUMNS = ["file", "cubin", "arch", "kernel", "mangled", "vrc", "vrc_merc", "cta_group", "ncols",
           "n_alloc", "n_dealloc", "n_relinquish", "n_mma", "n_exit", "n_call",
           "alloc_off", "relinq_off", "mma_before_relinquish", "ops", "mma_ops", "flags"]

def sh(*cmd, cwd=None, check=False):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        if check:
            raise RuntimeError(f"{cmd[0]} rc={r.returncode}: {r.stderr.strip()[-300:]}")
        return ""
    return r.stdout

# cuobjdump wrappers kept as module functions so tests can replace them
def dump_sass(cubin): return sh("cuobjdump", "-sass", cubin, check=True)
def dump_elf(cubin):  return sh("cuobjdump", "-elf", cubin, check=True)

def collect(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in files:
                    if f.endswith((".so", ".cubin", ".fatbin")) or ".so." in f:
                        out.append(os.path.join(root, f))
        else:
            out.append(p)
    return sorted(set(out))

def cubins_of(path, tmp):
    if path.endswith(".cubin"):
        return [path]
    listing = sh("cuobjdump", "-lelf", path)
    if not re.search(r"sm_10\d", listing):
        return []
    d = tempfile.mkdtemp(dir=tmp)
    sh("cuobjdump", "-xelf", "all", os.path.abspath(path), cwd=d)
    return sorted(c for c in glob.glob(os.path.join(d, "*.cubin")) if re.search(r"sm_10\d", c))

# ---------------------------------------------------------------- parsing
def parse_elf(text):
    """-> (arch or None, {mangled_kernel: vrc_value_or_None}) from `cuobjdump -elf` text."""
    vrc, kern, attr = {}, None, None
    m = ELF_SM.search(text)                       # header line: "64-bit ELF: ... sm=100a, toolkit=13.1"
    arch = f"sm_{m.group(1)}" if m else None
    for line in text.splitlines():
        m = NVINFO.match(line)
        if m: kern = m.group(1); vrc.setdefault(kern, None); attr = None; continue
        m = re.search(r"Attribute:\s+(\S+)", line)
        if m: attr = m.group(1); continue
        if kern and attr == "EIATTR_VRC_CTA_INIT_COUNT" and "Value:" in line:
            vrc[kern] = line.split("Value:")[1].strip().split()[0]; attr = None
    return arch, vrc

def parse_sass(text):
    """-> {mangled_kernel: [(offset, instruction_text), ...]} from `cuobjdump -sass` text."""
    fns, cur = {}, None
    for line in text.splitlines():
        m = FUNC.match(line)
        if m: cur = fns.setdefault(m.group(1) or m.group(2), []); continue
        m = INS.search(line)
        if m and cur is not None: cur.append((int(m.group(1), 16), m.group(2)))
    return fns

VRC_ATTR_ID = 0x4a   # EIATTR_VRC_CTA_INIT_COUNT

def merc_vrc(cubin):
    """-> {mangled_kernel: "0x.." | "absent"} from .nv.merc.nv.info.<kernel>, or None if unreadable."""
    try:
        buf = open(cubin, "rb").read()
        secs = nvinfo_patch.parse_sections(buf)
    except (OSError, AssertionError, ValueError, IndexError, SystemExit):
        return None
    out = {}
    for name, (off, size) in secs.items():
        if not name.startswith(".nv.merc.nv.info."):
            continue
        val = "absent"
        try:
            for _p, _fmt, attr, voff, _ln in nvinfo_patch.parse_records(buf, off, size):
                if attr == VRC_ATTR_ID:
                    val = f"0x{buf[voff]:x}"
        except SystemExit:
            val = "n/a"
        out[name[len(".nv.merc.nv.info."):]] = val
    return out or None

def mnemonic(t):
    return PRED.sub("", t).split()[0]

def ncols_of(ins, alloc_offs):
    """TMEM columns = 32 * immediate of the UMOV into the FIND_AND_SET source register."""
    out = set()
    for i, (o, t) in enumerate(ins):
        if o not in alloc_offs: continue
        m = ALLOC_SRC.search(t)
        if not m: continue
        for _, prev in reversed(ins[max(0, i - 12):i]):
            mm = re.search(rf"\bUMOV\s+{m.group(1)},\s*(0x[0-9a-f]+)", prev)
            if mm: out.add(int(mm.group(1), 16) * 32); break
    return sorted(out)

def analyze(ins):
    """Per-kernel facts from its instruction list."""
    alloc   = [o for o, t in ins if ALLOC.search(t)]
    dealloc = [o for o, t in ins if DEALLOC.search(t)]
    rel     = [o for o, t in ins if RELQ.search(t)]
    mma     = [o for o, t in ins if MMA.search(t)]
    ops     = sorted({mnemonic(t) for _, t in ins if "UTCATOMSWS" in t or "UVIRTCOUNT" in t})
    mma_ops = sorted({mnemonic(t) for _, t in ins if MMA.search(t)})
    cta     = "2" if any(".2CTA." in t for _, t in ins if "UTCATOMSWS" in t) else ("1" if alloc else "")
    mma_between, rel_before_alloc = None, False
    if alloc and rel:
        lo, hi = max(alloc), min(rel)
        if hi < lo: rel_before_alloc = True
        else: mma_between = sum(1 for o in mma if lo < o < hi)
    return dict(alloc=alloc, dealloc=dealloc, rel=rel, mma=mma, ops=ops, mma_ops=mma_ops, cta=cta,
                ncols=ncols_of(ins, set(alloc)), mma_between=mma_between,
                rel_before_alloc=rel_before_alloc,
                exits=sum(1 for _, t in ins if EXIT.search(t)),
                calls=sum(1 for _, t in ins if CALL.search(t)))

def flags_for(r, charged, v, vm=None, info=None):
    """v: governing VRC (merc copy when present); vm: merc copy; info: .nv.info copy."""
    al, de, rl = r["alloc"], r["dealloc"], r["rel"]
    flags = []
    if al and not rl: flags.append("NO_RELINQUISH(held_until_exit)")
    if r["mma_between"]: flags.append(f"MMA_BEFORE_RELINQUISH={r['mma_between']}")
    if r["rel_before_alloc"]: flags.append("RELINQUISH_ADDR_BEFORE_ALLOC")
    if (charged or de or rl) and not al: flags.append("CHARGED_WITHOUT_ALLOC")
    if (al or de) and not charged: flags.append("TMEM_OPS_BUT_UNCHARGED?")
    if charged and v not in ("0x80", "0x00000080"): flags.append(f"UNUSUAL_VRC={v}")
    if len(rl) > 1: flags.append(f"RELINQUISH_SITES={len(rl)}")
    if vm not in (None, "n/a") and int(vm if vm != "absent" else "0", 16) != int(info or "0", 16):
        flags.append("VRC_COPIES_DIFFER")
    return flags

def audit_cubin(cubin, src, include_all=False):
    """-> list of CSV rows (kernel = mangled; demangled later in the main process)."""
    elf_arch, vrc = parse_elf(dump_elf(cubin))
    sass = parse_sass(dump_sass(cubin))
    mvrc = merc_vrc(cubin)
    m = NAME_ARCH.search(os.path.basename(cubin)) or re.search(r"\bsm_1\d\d[a-z]*", cubin)
    arch = (m.group(m.lastindex or 0) if m else elf_arch) or ""
    rows = []
    for k in sorted(set(vrc) | set(sass)):
        v = vrc.get(k)
        vm = "n/a" if mvrc is None else mvrc.get(k, "n/a")
        eff = vm if vm not in ("n/a", "absent") else v     # the merc copy governs when present
        charged = eff not in (None, "0x0", "0x00000000")
        r = analyze(sass.get(k, []))
        if not (charged or r["alloc"] or r["dealloc"] or r["rel"] or include_all): continue
        al, rl = r["alloc"], r["rel"]
        rows.append(dict(file=src, cubin=os.path.basename(cubin), arch=arch, kernel=k, mangled=k,
                         vrc=v or "absent", vrc_merc=vm, cta_group=r["cta"], ncols="|".join(map(str, r["ncols"])),
                         n_alloc=len(al), n_dealloc=len(r["dealloc"]), n_relinquish=len(rl),
                         n_mma=len(r["mma"]), n_exit=r["exits"], n_call=r["calls"],
                         alloc_off=hex(min(al)) if al else "", relinq_off=hex(min(rl)) if rl else "",
                         mma_before_relinquish="" if r["mma_between"] is None else r["mma_between"],
                         ops="|".join(r["ops"]), mma_ops="|".join(r["mma_ops"]),
                         flags=";".join(flags_for(r, charged, eff, vm, v))))
    return rows

def audit_file(f, tmp, include_all=False):
    """Worker: one input file -> (rows, error_or_None). Never raises."""
    try:
        rows = []
        for c in cubins_of(f, tmp):
            rows.extend(audit_cubin(c, f, include_all))
        return rows, None
    except Exception as e:  # noqa: BLE001 - reported by the main process
        return [], f"{type(e).__name__}: {e}"

def demangle(names):
    names = sorted(set(names))
    if not names: return {}
    try:
        out = subprocess.run(["cu++filt"], input="\n".join(names) + "\n",
                             capture_output=True, text=True).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        out = []
    return dict(zip(names, out)) if len(out) == len(names) else {n: n for n in names}

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+"); ap.add_argument("-o", "--out", default="tmem_audit.csv")
    ap.add_argument("--all", action="store_true", help="also list kernels without TMEM permit ops")
    ap.add_argument("-j", "--jobs", type=int, default=int(os.environ.get("AUDIT_JOBS", 8)),
                    help="parallel files (default $AUDIT_JOBS or 8; 1 = inline, no pool)")
    a = ap.parse_args(argv)
    files, rows, errors = collect(a.paths), [], 0
    with tempfile.TemporaryDirectory() as tmp:
        if a.jobs <= 1:
            results = [(f, audit_file(f, tmp, a.all)) for f in files]
        else:
            with ProcessPoolExecutor(max_workers=a.jobs) as pool:
                futs = [(f, pool.submit(audit_file, f, tmp, a.all)) for f in files]
                results = [(f, fut.result()) for f, fut in futs]
        for f, (frows, err) in results:       # submission order == sorted file order
            if err: errors += 1; print(f"# error {f}: {err}", file=sys.stderr)
            rows.extend(frows)
    names = demangle([r["mangled"] for r in rows])
    for r in rows: r["kernel"] = names.get(r["mangled"], r["mangled"])
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} kernels from {len(files)} files ({errors} errors) -> {a.out}")
    for r in rows:
        if r["flags"]:
            print(f"{r['vrc']:>6}  rel={r['n_relinquish']}  cta={r['cta_group'] or '-'} "
                  f"ncols={r['ncols'] or '-':<4} {r['flags']:<40}  {r['kernel'][:110]}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
