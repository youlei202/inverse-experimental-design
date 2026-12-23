"""Recompute finite QICK results from the class counts and frozen lookup tables."""

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime
from fractions import Fraction as F
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit.new_cases import beta, masses, fixed_rejection

DIR = ROOT.parent / "data/qick"


def source(name):
    folder = ROOT.parent / "results/qick" if name.startswith("observed/") else DIR
    return folder / name


ALPHA, EPS = F(1, 5), F(3, 100)


def load(name):
    return json.loads(source(name).read_text(), parse_float=F)


def close(a, b):
    assert abs(a - b) < F(1, 10**11), (a, b)


def get_counts(csvfile):
    counts = [[0] * 8 for _ in range(2)]
    with source(csvfile).open() as f:
        for item in csv.DictReader(f):
            counts["ge".index(item["class"])][int(item["x"])] += int(item["count"])
    assert all(sum(x) == 50000 for x in counts)
    return counts


def lookup(cfg, states, n):
    d = max(cfg["mapping"]) + 1
    assert len(cfg["table"]) == d**n
    h = {}
    for word in product(range(states), repeat=n):
        i = sum(d**j * cfg["mapping"][s] for j, s in enumerate(reversed(word)))
        h[word] = cfg["table"][i]
    assert list(h.values()) == cfg["lifted"]
    return h


def check_tables(counts, tests, exact):
    qg, qe = map(masses, counts)
    p = tuple((a + b) / 2 for a, b in zip(qg, qe))
    margin = {}
    for name, q, n in (("G", qg, 1), ("E", qe, 1), ("E2", qe, 2)):
        oracle = beta(p, q, n, ALPHA)
        close(oracle, exact[name]["oracle"])
        for tag, policy in tests[name].items():
            if "mapping" not in policy or len(policy["mapping"]) != len(p):
                continue
            test = lookup(policy, len(p), n)
            fa = fixed_rejection(p, n, test.get)
            power = fixed_rejection(q, n, test.get)
            row = exact[name]["rules"][tag]
            close(fa, row["false_alarm"])
            close(power, row["power"])
            close(oracle - power, row["finite_gap"])
            if tag in ("shared3", "median_bit", "dedicated"):
                margin[name, tag] = (float(fa), float(power), float(oracle - power))
    tv = sum(abs(a - b) for a, b in zip(qg, qe)) / 2
    close(tv, exact["one_bit"]["tv"])
    gap = min(beta(p, q, 1, ALPHA) for q in (qg, qe)) - ALPHA * (1 + tv)
    close(gap, exact["one_bit"]["guaranteed_worst_gap"])
    print({"one_bit_gap": float(gap), "shared3": [margin[i, "shared3"] for i in ("G", "E", "E2")]})
    return margin


def check_replay(exact, independent):
    mc = load("observed/conditional_replay.json")
    statuses = {}
    for key, n in (("G", 1), ("E", 1), ("E2", 2)):
        record = mc[key]
        r = float(record["tv_radius"])
        assert (
            6 * 2 ** (8**n) * math.exp(-2 * record["replay_trials_per_law"] * r * r) <= 0.0050000001
        )
        assert record["oracle"][0] <= exact[key]["oracle"] <= record["oracle"][1]
        for tag, v in record["rules"].items():
            benchmarks = exact[key]["rules"][tag]
            for dest, src in (
                ("false_alarm", "false_alarm"),
                ("power", "power"),
                ("gap", "finite_gap"),
            ):
                assert v[dest][0] <= benchmarks[src] <= v[dest][1]
            passed = v["false_alarm"][1] <= ALPHA and v["gap"][1] <= EPS
            failed = v["false_alarm"][0] > ALPHA or v["gap"][0] > EPS
            assert v["decision"] == ("pass" if passed else "fail" if failed else "inconclusive")
            if (key, tag) in independent:
                statuses[key, tag] = v["decision"]
    print(statuses)


def run(holdout):
    model = load("frozen/model.json")
    choices = model["window_accuracy"]
    assert model["columns"] == min(int(k) for k, v in choices.items() if v >= F(3, 4))
    assert sorted(map(int, choices)) == list(range(16, model["columns"] + 1, 16))
    assert len(model["cuts"]) == 7 and sorted(set(model["cuts"])) == model["cuts"]
    tests = load("frozen/tests.json")
    design = check_tables(
        get_counts("frozen/calibration.csv"), tests, load("frozen/forecasts.json")
    )
    assert all(design[k, "median_bit"][2] > float(EPS) for k in ("G", "E"))
    assert all(design[k, "shared3"][2] < float(EPS) for k in ("G", "E"))
    if not holdout:
        return
    seal = json.loads((DIR / "snapshot.json").read_text())
    report = load("observed/integrity.json")
    assert datetime.fromisoformat(seal["witness_utc"]) < datetime.fromisoformat(report["start_utc"])
    assert (
        report["train_rows"] == 120000
        and report["test_rows"] == 100000
        and not report["duplicate_rows"]
    )
    assert hashlib.sha256((DIR / "lock.sha256").read_bytes()).hexdigest() == report["lock"]
    exact = load("observed/exact.json")
    score = check_tables(get_counts("observed/test.csv"), tests, exact)
    check_replay(exact, score)
    performance = load("observed/benchmark.json")["bench"]
    assert all(x["packed_bytes"] == (x["bits"] * x["rows"] + 7) // 8 for x in performance.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    run(parser.parse_args().holdout)
