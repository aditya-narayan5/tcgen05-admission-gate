#!/usr/bin/env python3
"""nvinfo_patch.py — inspect and in-place patch per-kernel .nv.info / .nv.merc.nv.info
attributes in a CUDA ELF cubin (Blackwell/Mercury-aware).

No sections are resized and no instruction bytes are modified.
"""
import argparse
import struct
import subprocess
import sys

FMT = {0x01: "NVAL", 0x02: "BVAL", 0x03: "HVAL", 0x04: "SVAL"}


def parse_sections(buf: bytes) -> dict[str, tuple[int, int]]:
    assert buf[:4] == b"\x7fELF" and buf[4] == 2 and buf[5] == 1, "expected ELF64 LE"
    (shoff,) = struct.unpack_from("<Q", buf, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", buf, 0x3A)
    hdrs = []
    for i in range(shnum):
        name, _t, _f, _a, off, size = struct.unpack_from("<IIQQQQ", buf, shoff + i * shentsize)
        hdrs.append((name, off, size))
    stroff = hdrs[shstrndx][1]

    def get_name(n: int) -> str:
        end = buf.index(b"\0", stroff + n)
        return buf[stroff + n : end].decode("ascii")

    return {get_name(n): (off, size) for n, off, size in hdrs}


def parse_records(buf: bytes, off: int, size: int):
    p, end = off, off + size
    while p < end:
        fmt, attr = buf[p], buf[p + 1]
        if fmt == 0x04:  # EIFMT_SVAL: u16 byte length followed by payload
            (ln,) = struct.unpack_from("<H", buf, p + 2)
            yield p, fmt, attr, p + 4, ln
            p += 4 + ln
        else:  # NVAL / BVAL / HVAL: 2-byte inline value field
            yield p, fmt, attr, p + 2, 2
            p += 4
    if p != end:
        sys.exit(f"parse error: ended at {p:#x}, section ends at {end:#x}")


def cuobjdump_attrs(cubin_path: str, kernel: str) -> list[tuple[str, str, str]]:
    """Return ordered list of (attr_name, fmt_name, value_str) from `cuobjdump -elf`."""
    r = subprocess.run(["cuobjdump", "-elf", cubin_path], capture_output=True, text=True, check=True)
    target = f".nv.info.{kernel}"
    in_sec = False
    out = []
    cur_attr = cur_fmt = None
    for line in r.stdout.splitlines():
        s = line.strip()
        if s.startswith(".nv.info."):
            if in_sec:
                break
            in_sec = (s == target)
            continue
        if not in_sec:
            continue
        if s.startswith("Attribute:"):
            if cur_attr is not None:
                out.append((cur_attr, cur_fmt or "", ""))
            cur_attr = s.split()[1]
            cur_fmt = None
        elif s.startswith("Format:"):
            cur_fmt = s.split()[1]
        elif s.startswith("Value:") and cur_attr is not None:
            val = line.split("Value:", 1)[1].strip()
            out.append((cur_attr, cur_fmt or "", val))
            cur_attr = cur_fmt = None
    if cur_attr is not None:
        out.append((cur_attr, cur_fmt or "", ""))
    return out


def _patch_one_section(buf: bytearray, secs: dict, sec_name: str, attr_id: int, new_value: int, expected_old: int | None):
    if sec_name not in secs:
        sys.exit(f"section {sec_name} not found")
    off, size = secs[sec_name]
    recs = list(parse_records(buf, off, size))
    hits = [r for r in recs if r[2] == attr_id]
    if len(hits) != 1:
        sys.exit(f"section {sec_name}: expected 1 record with attr_id={attr_id:#x}, found {len(hits)}")
    _p, fmt, _aid, vo, ln = hits[0]
    if ln not in (2, 4):
        sys.exit(f"{sec_name}: refusing to patch payload len={ln}")
    if fmt == 0x02 and not (0 <= new_value <= 0xFF):
        sys.exit(f"{sec_name}: BVAL value {new_value:#x} out of u8 range")
    old_val = int.from_bytes(buf[vo : vo + ln], "little")
    if expected_old is not None and old_val != expected_old:
        sys.exit(f"{sec_name}: expected old={expected_old:#x}, found {old_val:#x}")
    buf[vo : vo + ln] = new_value.to_bytes(ln, "little")
    return vo, old_val


def patch_attr(
    cubin_path: str,
    kernel: str,
    attr_name: str,
    new_value: int,
    out_path: str,
    expected_old: int | None = None,
    mode: str = "both",  # "both" | "sass_only" | "merc_only"
) -> tuple[int, int, int, list[int]]:
    """Patch a single scalar attribute in `.nv.info.<kernel>` and/or `.nv.merc.nv.info.<kernel>`."""
    buf = bytearray(open(cubin_path, "rb").read())
    secs = parse_sections(buf)
    sass_sec = f".nv.info.{kernel}"
    merc_sec = f".nv.merc.nv.info.{kernel}"
    if sass_sec not in secs:
        sys.exit(f"section {sass_sec} not found")

    # Resolve numeric attr_id by lining up `.nv.info.<kernel>` with `cuobjdump -elf`.
    recs = list(parse_records(buf, *secs[sass_sec]))
    elf_attrs = cuobjdump_attrs(cubin_path, kernel)
    if len(recs) != len(elf_attrs):
        sys.exit(f"record count mismatch for {kernel}: binary={len(recs)} vs cuobjdump={len(elf_attrs)}")
    matches = [(i, recs[i]) for i in range(len(recs)) if elf_attrs[i][0] == attr_name]
    if len(matches) != 1:
        sys.exit(f"expected 1 {attr_name} record in {kernel}, found {len(matches)}")
    idx, (_p, _fmt, attr_id, _vo, _ln) = matches[0]

    patched_offsets = []
    old_val = None
    if mode in ("both", "sass_only"):
        vo, old_val = _patch_one_section(buf, secs, sass_sec, attr_id, new_value, expected_old)
        patched_offsets.append(vo)
    if mode in ("both", "merc_only"):
        vo, ov = _patch_one_section(buf, secs, merc_sec, attr_id, new_value, expected_old)
        if old_val is None:
            old_val = ov
        patched_offsets.append(vo)

    open(out_path, "wb").write(buf)

    # Verify with cuobjdump -elf on the patched cubin (reflects .nv.info.<kernel>)
    post = cuobjdump_attrs(out_path, kernel)
    assert len(post) == len(elf_attrs), "post-patch record count changed!"
    expected_sass_val = new_value if mode in ("both", "sass_only") else old_val
    got_sass = int(post[idx][2].split()[0], 0)
    assert got_sass == expected_sass_val, f"cuobjdump reported {got_sass:#x}, expected {expected_sass_val:#x}"
    return attr_id, old_val, new_value, patched_offsets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cubin")
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--attr-name", default=None, help="e.g. EIATTR_VRC_CTA_INIT_COUNT")
    ap.add_argument("--value", type=lambda s: int(s, 0), default=None)
    ap.add_argument("--expect-old", type=lambda s: int(s, 0), default=None)
    ap.add_argument("--mode", choices=["both", "sass_only", "merc_only"], default="both")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()

    if a.attr_name is None:
        buf = open(a.cubin, "rb").read()
        secs = parse_sections(buf)
        off, size = secs[f".nv.info.{a.kernel}"]
        recs = list(parse_records(buf, off, size))
        elf_attrs = cuobjdump_attrs(a.cubin, a.kernel)
        assert len(recs) == len(elf_attrs), f"mismatch {len(recs)} vs {len(elf_attrs)}"
        for i, ((_p, fmt, attr_id, vo, ln), (aname, afmt, aval)) in enumerate(zip(recs, elf_attrs)):
            raw = buf[vo : vo + ln]
            print(
                f"[{i:2d}] id=0x{attr_id:02x} fmt={FMT.get(fmt, hex(fmt)):4s} len={ln:2d} "
                f"raw={raw.hex() if ln <= 8 else raw[:8].hex() + '...':19s} "
                f"{aname:<38s} {aval}"
            )
        return

    assert a.value is not None and a.out is not None, "--value and --out required when patching"
    attr_id, old_val, new_val, offs = patch_attr(
        a.cubin, a.kernel, a.attr_name, a.value, a.out, expected_old=a.expect_old, mode=a.mode
    )
    print(
        f"OK {a.kernel} [{a.mode}]: {a.attr_name} (id=0x{attr_id:02x}) "
        f"{old_val:#x} -> {new_val:#x} @ {[hex(o) for o in offs]} -> {a.out}"
    )


if __name__ == "__main__":
    main()
