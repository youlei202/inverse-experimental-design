"""Recompute the astronomical replay without importing its design code."""

import argparse
import csv
import json
import random
from fractions import Fraction as F
from datetime import datetime
from math import comb
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit.new_cases import beta, masses

DIR = ROOT.parent / "data/fermi_gbm/fermi"


def load(name):
    return json.loads((DIR / name).read_text(), parse_float=F)


def close(a, b):
    assert abs(a - b) < F(1, 10**11), (a, b)


def lower(k):
    """Test population failures. Invert SRS without replacement by exact integers."""
    for bad in range(60, -1, -1):
        probability = sum(
            F(comb(bad, h) * comb(60 - bad, 28 - h), comb(60, 28)) for h in range(28 - k + 1)
        )
        if probability > F(1, 40):
            return 60 - bad
    raise AssertionError


def average(blocks):
    assert all(sum(x["counts"]) == x["events"] for x in blocks)
    rows = [masses(x["counts"]) for x in blocks]
    return tuple(sum(v) / len(rows) for v in zip(*rows))


def inspect(p, frozen, report):
    sources = [masses(v["probabilities"]) for v in frozen["source"]["profiles"]]
    qs = [tuple((a + b) / 2 for a, b in zip(p, v)) for v in sources]
    alpha = F(1, 20)
    oracle = [beta(p, q, 1, alpha) for q in qs]
    for i, val in enumerate(oracle):
        close(val, report["oracle"][i])
    mix = tuple((a + b) / 2 for a, b in zip(*qs))
    cert = min(sum(oracle) / 2 - beta(p, mix, 1, alpha), min(oracle) - 2 * alpha)
    close(cert, report["any_binary_loss_lower"])
    ok = {}
    for name, cfg in frozen["rules"].items():
        all_ok = True
        lut = cfg["lut"]
        for task, decoder in zip(cfg["tasks"], cfg["decoder"]):
            if lut == "identity":
                h = decoder
            else:
                assert len(lut) == 128 and all(
                    min(row) >= 0 and len(row) == len(decoder) for row in lut
                )
                for row in lut:
                    close(sum(row), 1)
                h = [sum(a * b for a, b in zip(row, decoder)) for row in lut]
            assert 0 <= min(h) <= max(h) <= 1 + F(1, 10**12)
            fa = sum(a * b for a, b in zip(h, p))
            power = sum(a * b for a, b in zip(h, qs[task]))
            gap = oracle[task] - power
            row = report["rules"][name][("50", "100")[task]]
            for value, key in [(fa, "false_alarm"), (power, "power"), (gap, "loss")]:
                close(value, row[key])
            passed = fa <= alpha and gap <= F(1, 20) and power >= F(3, 10)
            if name != "raw128" or abs(fa - alpha) > F(1, 10**11):
                assert row["passes"] == passed
            all_ok = all_ok and passed
        ok[name] = all_ok
    failed = report["rules"]["shared_bit"]
    success = (
        cert > F(1, 20)
        and all(ok[k] for k in ("joint3", "switch50", "switch100"))
        and max(r["false_alarm"] for r in failed.values()) <= alpha
        and max(r["loss"] for r in failed.values()) > F(1, 20)
    )
    assert report["success"] == success
    return success


def run(holdout):
    protocol = load("protocol.json")
    assert len(set(protocol["universe"])) == 60 and len(protocol["heldout"]) == 28
    assert protocol["heldout"] == sorted(
        random.Random(int(protocol["seed"])).sample(protocol["universe"], 28)
    )
    assert set(protocol["calibration"]).isdisjoint(protocol["universe"])
    assert protocol["replacement"] == F(1, 2) and protocol["power_floor"] == F(3, 10)
    assert protocol["tail"] == F(1, 40)
    cal, frozen = load("calibration.json"), load("frozen.json")
    assert frozen["protocol"] == protocol and frozen["source"] == cal["source"]
    assert [b["day"] for b in cal["blocks"]] == protocol["calibration"]
    assert inspect(average(cal["blocks"]), frozen, frozen["forecast"])
    count = sum(inspect(average([b]), frozen, m) for b, m in zip(cal["blocks"], cal["daily"]))
    with (DIR / "readout.csv").open() as f:
        rows = list(csv.reader(f))[1:]
        assert len(rows) == 128
        for i, row in enumerate(rows):
            assert int(row[0]) == i
            joint = frozen["rules"]["joint3"]["lut"][i]
            for a, b in zip(row[1:4], joint):
                close(F(a), b)
            close(F(row[4]), frozen["rules"]["shared_bit"]["lut"][i][1])
    print(
        {
            "calibration_days_passing": count,
            "minimum_joint_successes": min(i for i in range(29) if lower(i) >= 42),
        }
    )
    if not holdout:
        return
    seal = json.loads((DIR / "snapshot.json").read_text())
    gettime = lambda f: datetime.fromisoformat((DIR / "validation" / f).read_text().strip())
    assert (
        datetime.fromisoformat(seal["witness_utc"])
        < gettime("started.utc")
        <= gettime("completed.utc")
    )
    data = load("validation/blocks.json")
    results = json.loads(
        (ROOT.parent / "results/fermi_gbm/fermi/validation/results.json").read_text(), parse_float=F
    )
    assert [b["day"] for b in data] == protocol["heldout"]
    observed = [b for b in data if "counts" in b]
    records = cal["blocks"] + observed
    assert len(set(r["sha256"] for r in records)) == len(records)
    assert all(x["end"] < y["start"] for x, y in zip(records, records[1:]))
    for block in observed:
        for policy, bits in (
            ("joint3", 2),
            ("shared_bit", 1),
            ("switch50", 1),
            ("switch100", 1),
            ("raw128", 7),
        ):
            rec = block["packed"][policy]
            assert rec["bits"] == bits and rec["bytes"] == (bits * block["events"] + 7) // 8
            assert sum(rec["observed_counts"]) == block["events"]
    k = sum(inspect(average([b]), frozen, results["days"][b["day"]]) for b in observed)
    if observed:
        inspect(average(observed), frozen, results["pool"])
    assert k == results["heldout_success"] and lower(k) == results["lower_success_count"]
    assert results["met"] == (lower(k) >= 42)
    print(
        {
            "joint_successes": k,
            "observed_days": len(observed),
            "lower_count": lower(k),
            "meets": results["met"],
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    run(parser.parse_args().holdout)
