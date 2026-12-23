"""Standard-library recheck of the original GBM tests in January 2025 and 2026."""

from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ROOT = REPO / "data/fermi_gbm"
sys.path.insert(0, str(REPO / "tests"))
from audit import check_fermi as audit

C = ROOT / "crossyear"


def read(path):
    return json.loads(path.read_text(), parse_float=F)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate():
    if not __debug__:
        raise ValueError("Run without -O")
    assert (
        digest(C / "seal.json")
        == "155443bc93d8a340f18869d8ac0918eab397c3b442f6131c4efb46d3b04156c7"
    )
    seal, start, end = [read(C / (f + ".json")) for f in ("seal", "started", "acquired")]
    assert seal["utc"] < start["utc"] < end["utc"]
    assert start["seal"] == digest(C / "seal.json") and end["sha256"] == digest(C / "blocks.json")
    for f in ["fermi/frozen.json", "fermi/protocol.json"]:
        assert digest(ROOT / f) == seal["files"][f]
    rows = read(C / "blocks.json")
    assert (
        [b["day"] for b in rows]
        == seal["dates"]
        == [f"{y}-01-{d:02}" for y in (2025, 2026) for d in range(1, 29)]
    )
    both = audit.load("calibration.json")["blocks"] + audit.load("validation/blocks.json") + rows
    assert len(set(b["sha256"] for b in both)) == len(both)
    assert all(a["end"] < b["start"] for a, b in zip(both, both[1:]))
    model = audit.load("frozen.json")
    raw = read(REPO / "results/fermi_gbm/crossyear/report.json")
    for year in ("2025", "2026"):
        records = [b for b in rows if b["day"].startswith(year)]
        ref = raw[year]
        assert len(records) == ref["observed"] == ref["total"] == 28 and ref["missing"] == []
        assert ref["events"] == sum(b["events"] for b in records)
        assert ref["compressed_bytes"] == sum(b["compressed_bytes"] for b in records)
        assert set(ref["daily"]) == {b["day"] for b in records}
        bad = []
        for b in records:
            assert len(b["counts"]) == 128 and min(b["counts"]) >= 0
            assert b["day"][2:].replace("-", "") + "_00z_v" in b["key"]
            if not audit.inspect(audit.average([b]), model, ref["daily"][b["day"]]):
                bad.append(b["day"])
        assert set(bad) == set(ref["failed"])
        assert ref["successes"] == 28 - len(bad) and ref["passed"] == (len(bad) <= 8)
        audit.inspect(audit.average(records), model, ref["pool"])
        print(year, ref["successes"], "/ 28. Failed:", ", ".join(bad), flush=True)
    assert raw["passed"] == (raw["2025"]["passed"] and raw["2026"]["passed"])
    subprocess.run(
        [sys.executable, "-B", str(HERE / "diagnose.py")],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    print("Verified 56 GBM tables, two yearly pools, and separate post hoc diagnostics.")


if __name__ == "__main__":
    validate()
