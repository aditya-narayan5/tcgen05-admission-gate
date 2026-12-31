"""Shared paths for the analysis scripts: they run from any directory, with no arguments."""
import csv
import gzip
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Per-CTA trace of the 4,736-CTA probe (`tcgen05_probe probe 4736 1000 3`, 2026-12-13).
PROBE_4736 = DATA / "followup_20261213" / "probe_grid4736W1000.csv.gz"


def open_text(path):
    """Open a CSV for reading, transparently decompressing *.gz."""
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", newline="")
    return open(path, newline="")


def rows(path):
    """Iterate a CSV (plain or gzipped) as dicts."""
    with open_text(path) as f:
        yield from csv.DictReader(f)


def fast_sms_cliff_lab():
    """Fast-die SM ids from the two-anchor die map measured on the 74/74 GPU (cliff_lab, 2026-12-13)."""
    return {int(r["smid"]) for r in rows(DATA / "cliff_lab_20261213" / "die_map.csv") if r["die"] == "1"}
