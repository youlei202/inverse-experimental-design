"""Reproduce the two primary endpoint certificates with no raw files or packages."""

import csv
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/qick"
RESULTS = ROOT / "results/qick"


def source(name):
    return (RESULTS if name.startswith("observed/") else DATA) / name


ALPHA, EPS = F(1, 5), F(3, 100)


def load(name):
    return json.loads(source(name).read_text(), parse_float=F)


def np_optimum(p, q):
    """Finite null has positive mass in each of these eight bins."""
    assert min(p) > 0
    mass, power = ALPHA, F(0)
    for k in sorted(range(8), key=lambda i: q[i] / p[i], reverse=True):
        used = min(mass, p[k])
        power += used * q[k] / p[k]
        mass -= used
    assert mass == 0
    return power


def check(file, reported):
    with source(file).open(newline="") as f:
        rows = list(csv.DictReader(f))
    data = {(row["class"], int(row["x"])): int(row["count"]) for row in rows}
    assert len(data) == len(rows) == 16
    fg = [[F(data[(key, i)], 50000) for i in range(8)] for key in "ge"]
    assert all(min(row) >= 0 and sum(row) == 1 for row in fg)
    p = [(x + y) / 2 for x, y in zip(*fg)]
    tv = sum(abs(x - y) for x, y in zip(*fg)) / 2
    baseline = load(reported)
    frozen = load("frozen/tests.json")
    print(file)
    for key, q in zip(("G", "E"), fg):
        optimal = np_optimum(p, q)
        assert abs(baseline[key]["oracle"] - optimal) < F(1, 10**11)
        print(f"{key}: oracle={float(optimal):.8f}", end="")
        for rule in ["dedicated", "shared3", "median_bit"]:
            test = frozen[key][rule]
            mapped = [test["table"][i] for i in test["mapping"]]
            assert mapped == test["lifted"]
            f = sum(a * b for a, b in zip(p, mapped))
            t = sum(a * b for a, b in zip(q, mapped))
            point = baseline[key]["rules"][rule]
            assert abs(point["false_alarm"] - f) < F(1, 10**11)
            assert abs(point["power"] - t) < F(1, 10**11)
            passed = f <= ALPHA and optimal - t <= EPS
            print(f", {rule} passes={passed}", end="")
        print()
    universal = min(np_optimum(p, q) for q in fg) - ALPHA * (1 + tv)
    assert abs(universal - baseline["one_bit"]["guaranteed_worst_gap"]) < F(1, 10**11)
    print(f"Any common binary worst gap >= {float(universal):.8f}")


if __name__ == "__main__":
    for row in (DATA / "lock.sha256").read_text().splitlines():
        digest, name = row.split("  ", 1)
        if name.startswith("frozen/") or name == "train-hashes.json":
            assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest
    check("frozen/calibration.csv", "frozen/forecasts.json")
    check("observed/test.csv", "observed/exact.json")
