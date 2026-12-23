"""Recount all 56 PHA histograms from NASA data. Requires fermi/requirements.txt."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
from astropy.io import fits
import numpy as np


def checked(block, folder, download):
    key = block["key"]
    path = folder / Path(key).name
    if not path.exists() and download:
        assert key.startswith("fermi/data/gbm/daily/")
        errors = []
        for base in (
            "https://nasa-heasarc.s3.amazonaws.com/",
            "https://heasarc.gsfc.nasa.gov/FTP/",
        ):
            try:
                with urllib.request.urlopen(base + key, timeout=80) as stream:
                    data = stream.read()
                if hashlib.sha256(data).hexdigest() != block["sha256"]:
                    raise ValueError("digest changed")
                with path.open("xb") as f:
                    f.write(data)
                break
            except Exception as exc:
                errors.append(str(exc))
        if not path.exists():
            raise RuntimeError([key, errors])
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == block["sha256"]
    with fits.open(path) as h:
        assert h[0].header["DETNAM"] == "NAI_00" and h[0].header["DATE-OBS"] == block["obs"]
        assert h[0].header["DATE-END"] == block["end_utc"]
        assert list(h["EBOUNDS"].data["CHANNEL"]) == list(range(128))
        p = h["EVENTS"].data["PHA"]
        t = h["EVENTS"].data["TIME"]
        assert len(t) == len(p) == block["events"] and t.nbytes == block["time_bytes"]
        assert (t.min(), t.max()) == (block["start"], block["end"])
        assert p.min() >= 0 and p.max() <= 127 and p.nbytes == block["pha_bytes"]
        hist = np.histogram(p, bins=np.arange(129) - 0.5)[0]
        np.testing.assert_array_equal(hist, block["counts"])
        return len(p)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    blocks = json.loads(
        (Path(__file__).resolve().parents[3] / "data/fermi_gbm/crossyear/blocks.json").read_text()
    )
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as pool:
        counts = list(pool.map(lambda b: checked(b, folder, "--download" in sys.argv[2:]), blocks))
    print(len(counts), "files rechecked,", sum(counts), "events")
