"""Optional FITS verification and end-to-end fixed two-bit packing."""

import argparse
import csv
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from evaluate import BASE, ROOT, RESULTS, require
from policy import CODES

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossyear.verify_raw import checked


def inspect(job):
    row, folder, download = job
    n = checked(row, folder, download)
    path = folder / Path(row["key"]).name
    with fits.open(path) as hd:
        x = hd["EVENTS"].data["PHA"].astype(np.int16)
        y = np.array(CODES, dtype=np.uint8)[x]
        # Independent check of every lookup assignment.
        correct = np.select(
            [(31 <= x) & (x <= 34), (47 <= x) & (x <= 53), np.isin(x, [30, 35, 36, 45, 46])],
            [1, 2, 3],
            0,
        )
        np.testing.assert_array_equal(y, correct)
        padded = np.pad(y, (0, (-n) % 4), mode="constant").reshape(-1, 4)
        buf = padded @ np.array([64, 16, 4, 1], dtype=np.uint8)
        restored = ((buf[:, None] >> np.array([6, 4, 2, 0])) & 3).reshape(-1)[:n]
        np.testing.assert_array_equal(restored, y)
        require(len(buf) == (n + 3) // 4, "wrong length")
        counts = np.bincount(y, minlength=4)
        return dict(
            day=row["day"],
            events=n,
            bytes=len(buf),
            sha256=hashlib.sha256(buf).hexdigest(),
            **{f"y{i}": int(m) for i, m in enumerate(counts)},
        )


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("run without optimization")
    p = argparse.ArgumentParser()
    p.add_argument("january", type=Path)
    p.add_argument("february", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    jobs = []
    for src, folder in [(ROOT / "crossyear", a.january), (BASE / "february", a.february)]:
        folder.mkdir(parents=True, exist_ok=True)
        for block in json.loads((src / "blocks.json").read_text()):
            if "counts" in block:
                jobs.append((block, folder, a.download))
    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(inspect, jobs))
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    dst = RESULTS / "robust/packing.csv"
    if a.write:
        with dst.open("x") as stream:
            stream.write(out.getvalue())
    else:
        require(out.getvalue() == dst.read_text(), "raw bytes or packed labels changed")
    print(
        len(records),
        "files,",
        sum(x["events"] for x in records),
        "events,",
        sum(x["bytes"] for x in records),
        "bytes independently decoded",
    )
