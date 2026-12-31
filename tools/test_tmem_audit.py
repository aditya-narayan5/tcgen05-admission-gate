"""Unit tests for tmem_audit.py using synthetic `cuobjdump -sass` / `-elf` text.

The instruction spellings below are copied from a real CUDA 13.1 `cuobjdump -sass` of an
sm_100a probe (tcgen05.alloc/relinquish/dealloc/mma via inline PTX), so the formats match
what the audit sees in production; no CUDA toolkit or GPU is needed to run these tests.
"""
import csv, os, stat, subprocess, sys, textwrap
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import tmem_audit as ta  # noqa: E402

# ---------------------------------------------------------------- synthetic SASS

def sass(kernel, body):
    """Wrap instruction lines into one `Function :` block in cuobjdump -sass layout."""
    lines = [f"\t\tFunction : {kernel}",
             '\t.headerflags\t@"EF_CUDA_ACCELERATORS EF_CUDA_SM100 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM100)"']
    for i, ins in enumerate(textwrap.dedent(body).strip().splitlines()):
        lines.append(f"        /*{i*16:04x}*/                   {ins.strip()} ;      /* 0x0000000000000000 */")
        lines.append(" " * 114 + "/* 0x000fe20000000000 */")
    return "\n".join(lines) + "\n"

HEADER = "\tcode for sm_100a\n\t.target\tsm_100a\n\n"

K_1CTA = sass("_Z5k1ctaPj", """
    LDC R1, c[0x0][0x37c]
    UMOV UR6, 0x2
    UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6
    BRA.U UP0, 0x60
    UMOV UR6, 0x2
    UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6
    BRA.U !UP0, 0x40
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80
    UTCHMMA gdesc[UR12], gdesc[UR14], tmem[UR9], tmem[UR6], idesc[UR7], UP0
    @P0 BRA.U.ANY 0x80
    UMOV UR4, 0x2
    UTCATOMSWS.AND URZ, UR4
    EXIT
    BRA 0xc0
""")

K_2CTA = sass("_Z5k2ctaPjmmj", """
    S2R R3, SR_CgaCtaId
    UMOV UR4, 0x4
    UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN UP0, UR4, UR4
    BRA.U UP0, 0x60
    UMOV UR4, 0x4
    UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN UP0, UR4, UR4
    BRA.U !UP0, 0x40
    UTCBAR.2CTA.MULTICAST
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80
    UTCCP.T.S.2CTA UR8, UR9
    UTCHMMA.2CTA gdesc[UR8], gdesc[UR10], tmem[UR7], tmem[UR4], idesc[UR5], UPT
    UMOV UR5, 0x4
    UTCATOMSWS.AND URZ, UR5
    EXIT
""")

K_NOREL = sass("_Z7k_norelPj", """
    UMOV UR6, 0x1
    UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6
    BRA.U !UP0, 0x10
    UTCHMMA gdesc[UR12], gdesc[UR14], tmem[UR9], tmem[UR6], idesc[UR7], UP0
    UTCATOMSWS.AND URZ, UR6
    EXIT
""")

K_MMA_FIRST = sass("_Z9k1cta_mmaPjmmji", """
    UMOV UR6, 0x10
    UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6
    BRA.U !UP0, 0x00
    UMOV UR4, URZ
    UTCHMMA gdesc[UR12], gdesc[UR14], tmem[UR9], tmem[UR6], idesc[UR7], UP0
    UTCQMMA gdesc[UR12], gdesc[UR14], tmem[UR9], tmem[UR6], idesc[UR7], UP0
    @P0 BRA.U.ANY 0x40
    UTCHMMA.2CTA gdesc[UR12], gdesc[UR14], tmem[UR9], tmem[UR6], idesc[UR7], UP0
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80
    UTCATOMSWS.AND URZ, UR6
    EXIT
""")

K_PLAIN = sass("_Z7k_plainPj", """
    S2R R5, SR_TID.X
    STG.E desc[UR4][R2.64], R5
    EXIT
""")

def elf(vrc_by_kernel, sm="100a"):
    out = [f"\n64-bit ELF: type=ET_EXEC, ABI=8, sm={sm}, toolkit=13.1, flags=0x6006402",
           "Sections:", "Index Offset   Size ES Align   Type   Flags Link Info Name"]
    for i, k in enumerate(vrc_by_kernel):   # section-header table lines must NOT be taken as blocks
        out.append(f"    {i+9:x}   1b6c     48  0  4   CUDA_INFO   40    3   14 .nv.info.{k}")
        out.append(f"   {i+0x2a:x}   6e9c     54  0  4   CUDA_INFO 10000040  35   23 .nv.merc.nv.info.{k}")
    out += ["", ".nv.info", "\t<0x1>", "\tAttribute:\tEIATTR_REGCOUNT", "\tFormat:\tEIFMT_HVAL", "\tValue:\t0x10"]
    for k, v in vrc_by_kernel.items():
        out += [f".nv.info.{k}", "\t<0x1>", "\tAttribute:\tEIATTR_CUDA_API_VERSION", "\tFormat:\tEIFMT_SVAL",
                "\tValue:\t0x83"]
        if v is not None:
            out += ["\t<0x6>", "\tAttribute:\tEIATTR_VRC_CTA_INIT_COUNT", "\tFormat:\tEIFMT_SVAL", f"\tValue:\t{v}"]
        out += ["\t<0x7>", "\tAttribute:\tEIATTR_EXIT_INSTR_OFFSETS", "\tFormat:\tEIFMT_SVAL", "\tValue:\t0x60"]
    return "\n".join(out) + "\n"

ALL_SASS = HEADER + K_1CTA + K_2CTA + K_NOREL + K_MMA_FIRST + K_PLAIN
ALL_VRC = {"_Z5k1ctaPj": "0x80", "_Z5k2ctaPjmmj": "0x80", "_Z7k_norelPj": "0x80",
           "_Z9k1cta_mmaPjmmji": "0x80", "_Z7k_plainPj": "0x0"}
ALL_ELF = elf(ALL_VRC)

def rows_for(sass_text, elf_text, monkeypatch, cubin="deadbeef0000__sm_103a__x.cubin", include_all=False):
    monkeypatch.setattr(ta, "dump_sass", lambda p: sass_text)
    monkeypatch.setattr(ta, "dump_elf", lambda p: elf_text)
    return {r["mangled"]: r for r in ta.audit_cubin(cubin, cubin, include_all)}

# ---------------------------------------------------------------- unit tests

def test_mnemonic_keeps_leading_U():
    assert ta.mnemonic("UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6") == "UTCATOMSWS.FIND_AND_SET.ALIGN"
    assert ta.mnemonic("@!UP1 UVIRTCOUNT.DEALLOC.SMPOOL 0x80") == "UVIRTCOUNT.DEALLOC.SMPOOL"
    assert ta.mnemonic("@P0 BRA.U.ANY 0x40") == "BRA.U.ANY"
    assert ta.mnemonic("@UPT UTCATOMSWS.AND URZ, UR4") == "UTCATOMSWS.AND"

def test_regexes_tolerate_2cta_and_align():
    assert ta.ALLOC.search("UTCATOMSWS.FIND_AND_SET UP0, UR6, UR6")
    assert ta.ALLOC.search("UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6")
    assert ta.ALLOC.search("UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN UP0, UR4, UR4")
    assert not ta.DEALLOC.search("UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN UP0, UR4, UR4")  # '_AND_' is not '.AND'
    assert ta.DEALLOC.search("UTCATOMSWS.AND URZ, UR5")
    assert ta.DEALLOC.search("UTCATOMSWS.2CTA.AND URZ, UR5")
    assert ta.RELQ.search("UVIRTCOUNT.DEALLOC.SMPOOL 0x80")
    assert ta.RELQ.search("UVIRTCOUNT.DEALLOC 0x80")
    for m in ("UTCHMMA", "UTCHMMA.2CTA", "UTCQMMA", "UTCIMMA.2CTA"):
        assert ta.MMA.search(f"{m} gdesc[UR8], gdesc[UR10], tmem[UR7]"), m
    for non in ("UTCBAR.2CTA.MULTICAST", "UTCCP.T.S.2CTA UR8, UR9", "UTCATOMSWS.AND URZ, UR5"):
        assert not ta.MMA.search(non), non

def test_parse_sass_splits_per_kernel():
    fns = ta.parse_sass(ALL_SASS)
    assert set(fns) == set(ALL_VRC)
    assert fns["_Z7k_plainPj"][0] == (0x0, "S2R R5, SR_TID.X")
    assert fns["_Z5k1ctaPj"][2] == (0x20, "UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6")
    assert all(len(v) > 0 for v in fns.values())

def test_parse_sass_accepts_nvdisasm_text_labels():
    fns = ta.parse_sass(".text._Z3fooPf:\n        /*0000*/  EXIT ;  /* 0x0 */\n")
    assert fns == {"_Z3fooPf": [(0, "EXIT")]}

def test_parse_elf_vrc_and_arch():
    arch, vrc = ta.parse_elf(ALL_ELF)
    assert arch == "sm_100a"
    assert vrc == ALL_VRC
    _, vrc2 = ta.parse_elf(elf({"_Z1kv": None}))
    assert vrc2 == {"_Z1kv": None}          # kernel listed, no VRC attribute -> None ("absent")

def test_ncols_from_umov():
    ins = ta.parse_sass(K_1CTA)["_Z5k1ctaPj"]
    assert ta.ncols_of(ins, {o for o, t in ins if ta.ALLOC.search(t)}) == [64]
    ins = ta.parse_sass(K_MMA_FIRST)["_Z9k1cta_mmaPjmmji"]
    assert ta.ncols_of(ins, {o for o, t in ins if ta.ALLOC.search(t)}) == [512]
    ins = ta.parse_sass(K_2CTA)["_Z5k2ctaPjmmj"]
    assert ta.ncols_of(ins, {o for o, t in ins if ta.ALLOC.search(t)}) == [128]

# ---------------------------------------------------------------- per-kernel analysis via audit_cubin

def test_1cta_relinquish_before_mma_is_clean(monkeypatch):
    r = rows_for(ALL_SASS, ALL_ELF, monkeypatch)["_Z5k1ctaPj"]
    assert r["flags"] == ""
    assert (r["cta_group"], r["ncols"], r["vrc"]) == ("1", "64", "0x80")
    assert (r["n_alloc"], r["n_dealloc"], r["n_relinquish"], r["n_mma"]) == (2, 1, 1, 1)
    assert r["mma_before_relinquish"] == 0
    assert r["alloc_off"] == "0x20" and r["relinq_off"] == "0x70"
    assert r["ops"] == "UTCATOMSWS.AND|UTCATOMSWS.FIND_AND_SET.ALIGN|UVIRTCOUNT.DEALLOC.SMPOOL"
    assert r["mma_ops"] == "UTCHMMA"
    assert r["arch"] == "sm_103a"               # from the harvested file name, not the dump

def test_2cta_not_flagged_charged_without_alloc(monkeypatch):
    r = rows_for(ALL_SASS, ALL_ELF, monkeypatch)["_Z5k2ctaPjmmj"]
    assert "CHARGED_WITHOUT_ALLOC" not in r["flags"]
    assert r["flags"] == ""
    assert (r["cta_group"], r["ncols"]) == ("2", "128")
    assert (r["n_alloc"], r["n_dealloc"], r["n_relinquish"], r["n_mma"]) == (2, 1, 1, 1)
    assert r["mma_ops"] == "UTCHMMA.2CTA"
    assert "UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN" in r["ops"]

def test_no_relinquish_flag(monkeypatch):
    r = rows_for(ALL_SASS, ALL_ELF, monkeypatch)["_Z7k_norelPj"]
    assert r["flags"] == "NO_RELINQUISH(held_until_exit)"
    assert r["n_relinquish"] == 0 and r["relinq_off"] == "" and r["mma_before_relinquish"] == ""

def test_mma_before_relinquish_count(monkeypatch):
    r = rows_for(ALL_SASS, ALL_ELF, monkeypatch)["_Z9k1cta_mmaPjmmji"]
    assert r["flags"] == "MMA_BEFORE_RELINQUISH=3"
    assert r["mma_before_relinquish"] == 3 and r["n_mma"] == 3
    assert r["ncols"] == "512" and r["cta_group"] == "1"
    assert r["mma_ops"] == "UTCHMMA|UTCHMMA.2CTA|UTCQMMA"

def test_multi_kernel_cubin_is_analysed_per_kernel(monkeypatch):
    rows = rows_for(ALL_SASS, ALL_ELF, monkeypatch)
    assert set(rows) == set(ALL_VRC) - {"_Z7k_plainPj"}       # uncharged, no TMEM ops -> omitted
    assert rows_for(ALL_SASS, ALL_ELF, monkeypatch, include_all=True)["_Z7k_plainPj"]["flags"] == ""
    # every row carries only its own kernel's counts
    assert [rows[k]["n_relinquish"] for k in ("_Z5k1ctaPj", "_Z5k2ctaPjmmj", "_Z7k_norelPj")] == [1, 1, 0]

def test_charged_without_alloc_and_uncharged_flags(monkeypatch):
    sass_text = HEADER + sass("_Z1av", "UVIRTCOUNT.DEALLOC.SMPOOL 0x80\nEXIT") + sass("_Z1bv", "EXIT") + K_1CTA
    rows = rows_for(sass_text, elf({"_Z1av": "0x80", "_Z1bv": "0x80", "_Z5k1ctaPj": None}), monkeypatch)
    assert rows["_Z1av"]["flags"] == "CHARGED_WITHOUT_ALLOC"           # relinquish, no alloc
    assert rows["_Z1bv"]["flags"] == "CHARGED_WITHOUT_ALLOC"           # VRC-charged, nothing in SASS
    assert rows["_Z5k1ctaPj"]["flags"] == "TMEM_OPS_BUT_UNCHARGED?"
    assert rows["_Z5k1ctaPj"]["vrc"] == "absent"

def test_relinquish_addr_before_alloc_and_unusual_vrc(monkeypatch):
    body = """
        UVIRTCOUNT.DEALLOC.SMPOOL 0x80
        UMOV UR6, 0x8
        UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6
        UTCHMMA gdesc[UR12], gdesc[UR14], tmem[UR9], tmem[UR6], idesc[UR7], UP0
        UVIRTCOUNT.DEALLOC.SMPOOL 0x80
        EXIT"""
    r = rows_for(HEADER + sass("_Z1wv", body), elf({"_Z1wv": "0x40"}), monkeypatch)["_Z1wv"]
    assert r["flags"].split(";") == ["RELINQUISH_ADDR_BEFORE_ALLOC", "UNUSUAL_VRC=0x40", "RELINQUISH_SITES=2"]
    assert r["mma_before_relinquish"] == ""

def test_arch_fallback_to_elf_header(monkeypatch):
    r = rows_for(ALL_SASS, elf(ALL_VRC, sm="103a"), monkeypatch, cubin="/tmp/x/plain.cubin")["_Z5k1ctaPj"]
    assert r["arch"] == "sm_103a"

def test_demangle_fallback_when_cufilt_missing(monkeypatch):
    def boom(*a, **k): raise FileNotFoundError("cu++filt")
    monkeypatch.setattr(ta.subprocess, "run", boom)
    assert ta.demangle(["_Z5k1ctaPj"]) == {"_Z5k1ctaPj": "_Z5k1ctaPj"}

# ---------------------------------------------------------------- end-to-end main() with a fake cuobjdump

@pytest.fixture
def fake_toolchain(tmp_path, monkeypatch):
    """A `cuobjdump` on PATH that replays canned text (works across process-pool workers too)."""
    bindir = tmp_path / "bin"; bindir.mkdir()
    (tmp_path / "sass.txt").write_text(ALL_SASS); (tmp_path / "elf.txt").write_text(ALL_ELF)
    tool = bindir / "cuobjdump"
    tool.write_text(f"""#!{sys.executable}
import sys
if "broken" in sys.argv[-1]: sys.stderr.write("cuobjdump fatal   : Invalid fatbin header\\n"); sys.exit(1)
sys.stdout.write(open({str(tmp_path / 'sass.txt')!r} if sys.argv[1] == "-sass" else {str(tmp_path / 'elf.txt')!r}).read())
""")
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    (bindir / "cu++filt").write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write(sys.stdin.read().replace('_Z', 'demangled_'))\n")
    (bindir / "cu++filt").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    cubins = tmp_path / "cubins"; cubins.mkdir()
    for name in ("bbbb00000000__sm_100a__y.cubin", "aaaa00000000__sm_103a__x.cubin", "cccc00000000__sm_100a__broken.cubin"):
        (cubins / name).write_bytes(b"\x7fELF")
    return tmp_path, cubins

@pytest.mark.parametrize("jobs", [1, 3])
def test_main_end_to_end(fake_toolchain, capsys, jobs):
    tmp_path, cubins = fake_toolchain
    out = tmp_path / "audit.csv"
    assert ta.main([str(cubins), "-o", str(out), "-j", str(jobs)]) == 0
    cap = capsys.readouterr()
    assert "# error" in cap.err and "broken.cubin" in cap.err            # logged, not a crash
    assert "8 kernels from 3 files (1 errors)" in cap.out
    assert "NO_RELINQUISH(held_until_exit)" in cap.out and "MMA_BEFORE_RELINQUISH=3" in cap.out
    rows = list(csv.DictReader(open(out)))
    assert list(rows[0]) == ta.COLUMNS and {"kernel", "flags"} <= set(rows[0])
    # deterministic: sorted by file name, kernels sorted by mangled name within a file
    assert [r["cubin"] for r in rows] == ["aaaa00000000__sm_103a__x.cubin"] * 4 + ["bbbb00000000__sm_100a__y.cubin"] * 4
    assert [r["arch"] for r in rows] == ["sm_103a"] * 4 + ["sm_100a"] * 4
    assert rows[0]["kernel"].startswith("demangled_") and rows[0]["mangled"].startswith("_Z")
    assert all(r["kernel"] == r["mangled"].replace("_Z", "demangled_") for r in rows)
    flagged = {r["mangled"]: r["flags"] for r in rows if r["cubin"].startswith("aaaa")}
    assert flagged == {"_Z5k1ctaPj": "", "_Z5k2ctaPjmmj": "", "_Z7k_norelPj": "NO_RELINQUISH(held_until_exit)",
                       "_Z9k1cta_mmaPjmmji": "MMA_BEFORE_RELINQUISH=3"}

def test_main_writes_header_for_empty_input(tmp_path):
    out = tmp_path / "empty.csv"
    assert ta.main([str(tmp_path), "-o", str(out), "-j", "1"]) == 0
    assert open(out).read().strip() == ",".join(ta.COLUMNS)

FOLLOWUP = os.path.join(os.path.dirname(__file__), "..", "build", "followup_cubins")

@pytest.mark.skipif(not os.path.isdir(FOLLOWUP), reason="run tools/build_followup_cubins.py first (needs nvcc)")
def test_merc_vrc_reads_the_driver_copy():
    orig = ta.merc_vrc(os.path.join(FOLLOWUP, "F_dormant_orig.cubin"))
    merc = ta.merc_vrc(os.path.join(FOLLOWUP, "F_dormant_merc0x00.cubin"))
    info = ta.merc_vrc(os.path.join(FOLLOWUP, "F_dormant_info0x00.cubin"))
    assert orig["k_dormant"] == "0x80" and merc["k_dormant"] == "0x0" and info["k_dormant"] == "0x80"
    assert ta.merc_vrc(os.devnull) is None
