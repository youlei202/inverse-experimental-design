"""Reproduce the two disjoint transfers. The public data files are not vendored."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

BLOCK = 10_000 * 1540 * 8
CHECKS = {
    "trainY": "6e88a8afc3c75d45942f12a1350250eb",
    "testY": "74f5f7ddd92fa414ef518ee7dba4f1b6",
    "testX": "1616ed987b5bbb279cbe25d23f0e4b09",
}
PUBLIC = "https://zenodo.org/records/14427490/files/"
API = "https://zenodo.org/api/records/14427490/files/"


def digest(path, algo="sha256"):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, algo).hexdigest()


def download(folder, split, block=None):
    labels = block is None
    fname = f"0528_{'y' if labels else 'X'}_{split}_0_770.npy"
    expected = (7_200_128 if split == "train" else 800_128) if labels else BLOCK
    key = f"{split}Y.npy" if labels else f"{split}-{block:02d}.bin"
    offset = 0 if labels else (128 + block * BLOCK)
    if split == "test" and block == 0:
        expected, offset = BLOCK + 128, 0
    end = offset + expected - 1
    size = 128 + (90 if split == "train" else 10) * BLOCK
    dst = folder / key
    if dst.exists() and dst.stat().st_size == expected:
        return dst
    temp = dst.with_suffix(".partial")
    for j in range(6):
        url = API + fname + "/content" if j % 2 else PUBLIC + fname + "?download=1"
        opts = [] if labels else ["--range", f"{offset}-{end}"]
        c = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "12",
                "--max-time",
                "240",
                *opts,
                url,
                "-D",
                "-",
                "-o",
                str(temp),
            ],
            capture_output=True,
            text=True,
        )
        if (
            c.returncode == 0
            and temp.stat().st_size == expected
            and (labels or f"bytes {offset}-{end}/{size}" in c.stdout)
        ):
            os.replace(temp, dst)
            print(
                datetime.now(timezone.utc).isoformat(),
                key,
                offset,
                end,
                digest(dst),
                url,
                flush=True,
            )
            return dst
        time.sleep(2**j)
    raise OSError("Transfer failed for " + key)


def verify(folder, split):
    y = folder / (split + "Y.npy")
    if digest(y, "md5") != CHECKS[split + "Y"]:
        raise ValueError(f"{split} label checksum mismatch")
    paths = [folder / f"{split}-{i:02d}.bin" for i in range(12 if split == "train" else 10)]
    if split == "test":
        checksum = hashlib.md5()
        for path in paths:
            checksum.update(path.read_bytes())
        if checksum.hexdigest() != CHECKS["testX"]:
            raise ValueError("The concatenated test file differs from Zenodo.")
    result = {x.name: digest(x) for x in paths + [y]}
    if split == "train":
        frozen = Path(__file__).resolve().parents[2] / "data/qick/train-hashes.json"
        if frozen.exists() and json.loads(frozen.read_text()) != result:
            raise ValueError("Calibration bytes differ from the frozen range digests")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["train", "test"])
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    download(a.folder, a.split)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(
            pool.map(
                lambda i: download(a.folder, a.split, i), range(12 if a.split == "train" else 10)
            )
        )
    print(json.dumps(verify(a.folder, a.split), indent=2))
