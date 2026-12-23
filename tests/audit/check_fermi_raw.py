"""Verify the archived GBM cache and regenerate PHA histograms from FITS."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits


def verify(cache):
    base = Path(__file__).resolve().parents[2] / "data/fermi_gbm/fermi"
    cal = json.loads((base / "calibration.json").read_text())
    heldout = json.loads((base / "validation/blocks.json").read_text())

    def checked_file(row):
        path = cache / Path(row["key"]).name
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"]
        return path

    source = cal["source"]
    with fits.open(checked_file(source)) as f:
        assert f[0].header["DETNAM"] == "NAI_00"
        assert list(f[1].data["CHANNEL"]) == list(range(128))
        for line in source["profiles"]:
            energy = line["source_keV"]
            data = f[2].data
            (i,) = np.flatnonzero((data["ENERG_LO"] <= energy) & (data["ENERG_HI"] > energy))
            r = data["MATRIX"][i].astype("f8")
            assert len(r) == 128 and int(data["N_GRP"][i]) == 1
            assert int(data["F_CHAN"][i][0]) == 1 and int(data["N_CHAN"][i][0]) == 128
            np.testing.assert_array_equal(r / r.sum(), line["probabilities"])
    verified, total = 0, 0
    for row in cal["blocks"] + heldout:
        if "counts" not in row:
            continue
        path = checked_file(row)
        assert row["day"].replace("-", "")[2:] + "_00z" in path.name
        with fits.open(path) as f:
            assert f[0].header["DETNAM"] == "NAI_00"
            assert list(f["EBOUNDS"].data["CHANNEL"]) == list(range(128))
            events = f["EVENTS"].data
            assert events["TIME"].min() == row["start"] and events["TIME"].max() == row["end"]
            assert events["TIME"].nbytes == row["time_bytes"]
            channels = events["PHA"]
            assert channels.nbytes == row["pha_bytes"]
            np.testing.assert_array_equal(np.bincount(channels, minlength=128), row["counts"])
            assert channels.size == row["events"]
            total += channels.size
        verified += 1
    print({"files_verified": verified, "response_rows": len(source["profiles"]), "events": total})


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
