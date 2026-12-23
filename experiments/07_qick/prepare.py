"""Use only the previously selected calibration bytes to freeze the design."""

import argparse
import hashlib
from pathlib import Path
from protocol import (
    HERE,
    fit_score,
    project,
    tally,
    policies,
    write,
    save_counts,
    PERCENTILES,
    source_blocks,
    evaluate,
    fingerprint,
)
from fetch import verify
import numpy as np


def main(folder):
    dest = Path("build/qick/frozen")
    if dest.exists():
        raise FileExistsError("Refusing to overwrite an existing frozen design.")
    verify(folder, "train")
    train_digest = hashlib.sha256(b"".join(sorted(fingerprint(folder, "train")))).hexdigest()
    model = fit_score(folder)
    model["training_sha256_set"] = train_digest
    y, data = project(folder, "train", model)
    cuts = np.quantile(data[:, 0], PERCENTILES)
    if len(np.unique(cuts)) != 7:
        raise ValueError("Tied cuts require a smaller finite alphabet before freezing")
    model["cuts"] = cuts
    bins = np.searchsorted(cuts, data[:, 0])
    counts = tally(bins, y)
    tests = policies(counts, y, data, model)
    forecasts = evaluate(counts, y, data, model, tests)
    dest.mkdir(parents=True)
    save_counts(dest / "calibration.csv", counts)
    write(dest / "model.json", model)
    write(dest / "tests.json", tests)
    write(dest / "forecasts.json", forecasts)
    write(dest / "calibration_blocks.json", source_blocks(bins, y, tests))
    spec = dict(
        states=list("01234567"),
        null={"g": 0.5, "e": 0.5},
        plans=[
            dict(
                name=j.upper(),
                alt=j,
                n=1,
                alpha=0.20,
                design_alpha=0.192,
                epsilon=0.03,
                lengths=[2] if j == "e" else [],
            )
            for j in ("g", "e")
        ],
        device=dict(
            labels=2, mode="fixed", readout="randomized", candidates=[[0, 0, 1, 1, 1, 1, 2, 2]]
        ),
        sampling="empirical",
        confidence=0.975,
    )
    write(dest / "method.json", spec)
    print("Calibration predictions only", forecasts["one_bit"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
