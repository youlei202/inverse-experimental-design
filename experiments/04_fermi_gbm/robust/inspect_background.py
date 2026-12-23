"""Audit one histogram under the fixed rule. No fitting and no file writes."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from evaluate import (
    ALPHA,
    BASE,
    ENERGIES,
    EPS,
    FLOOR,
    OLD,
    ROOT,
    SIGNALS,
    Case,
    cases,
    distribution,
    load,
    mix,
    np_rule,
    require,
)
from policy import CODES, mass4

CELLS = tuple(tuple(x for x, y in enumerate(CODES) if y == k) for k in range(4))


def full_range(r, s):
    """Sharp envelope over all real distributions with the same four masses."""
    t = mass4(s)
    smallest = [min(cell, key=s.__getitem__) for cell in CELLS]
    m = tuple(s[x] for x in smallest)
    low = (ALPHA + np_rule(r, t)[0]) / 2
    high = (ALPHA + 1 - sum(m) + np_rule(r, m)[0]) / 2
    # Construct both extreme distributions, and verify on the 128 raw channels.
    proportional = [F(0)] * 128
    concentrated = [F(0)] * 128
    for i, cell in enumerate(CELLS):
        concentrated[smallest[i]] = r[i]
        for x in cell:
            proportional[x] = r[i] * s[x] / t[i] if t[i] else r[i] / len(cell)
    for p, v in [(proportional, low), (concentrated, high)]:
        require(mass4(p) == r and np_rule(p, mix(p, s))[0] == v, "identification formula")
    return low, high, smallest


def inspect(counts):
    if (
        len(counts) not in [4, 128]
        or any(type(x) is not int or x < 0 for x in counts)
        or sum(counts) < 500
    ):
        raise ValueError("Provide 4 or 128 nonnegative integer counts with sum >= 500")
    raw = len(counts) == 128
    # The rank procedure only uses totals. For four counts, any representative
    # works. It must not be used to claim a specific raw benchmark.
    p_counts = (
        counts if raw else [counts[y] if x == CELLS[y][0] else 0 for x, y in enumerate(CODES)]
    )
    c = Case({"day": "audit", "events": sum(counts), "counts": p_counts})
    n = mass4(c.counts)
    r = distribution(n)
    out = {"events": c.n, "label_counts": n, "raw_available": raw, "by_energy": {}}
    for i, E in enumerate(ENERGIES):
        low, high, example = full_range(r, SIGNALS[i])
        b = c.ranks(i, 499)[0]["power"]
        status = (
            "fail"
            if b < max(FLOOR, low - EPS)
            else "guaranteed"
            if b >= max(FLOOR, high - EPS)
            else "inconclusive"
        )
        row = {
            "rank499_power": b,
            "rank499_false_alarm": ALPHA,
            "full_power_range": (low, high),
            "rank499_loss_range": (low - b, high - b),
            "labels_only_screen": status,
            "high_endpoint_channels": example,
        }
        if raw:
            # Even a test that uses 499 reference labels and knows the file
            # distribution cannot exceed this upper bound.
            relaxed = (ALPHA + np_rule(r, mass4(SIGNALS[i]), min(1, ALPHA + F(499, c.n)))[0]) / 2
            require(low <= c.beta[i] <= high, "observed full score outside range")
            row.update(
                raw_optimum=c.beta[i],
                required=c.target[i],
                rank499_pass=b >= c.target[i],
                rank499_loss=c.beta[i] - b,
                old_three_retuned=c.best_on(i, OLD)[0]["power"],
                four_retuned=low,
                postprocess_upper_499=relaxed,
                must_recode_for_up_to_499=relaxed < c.target[i],
            )
        out["by_energy"][E] = row
    return out


def verify():
    dates = cases()
    for c in dates:
        raw = inspect(c.counts)
        reduced = inspect(mass4(c.counts))
        for E in ENERGIES:
            a = raw["by_energy"][E]
            r = reduced["by_energy"][E]
            require(all(a[k] == v for k, v in r.items()), "inconsistent views")
            require(
                a["rank499_pass"] and a["labels_only_screen"] == "inconclusive",
                "unexpected identification status",
            )
            other = [0] * 128
            for n, x in zip(raw["label_counts"], r["high_endpoint_channels"], strict=True):
                other[x] = n
            twin = Case({"day": "twin", "events": c.n, "counts": other})
            result = twin.ranks(ENERGIES.index(E), 499)[0]
            require(
                result["power"] == a["rank499_power"] and not result["passes"],
                "paired finite witness",
            )
    feb = next(c for c in cases(BASE / "february/blocks.json") if c.day == "2026-02-11")
    dist = min(sum(mass4(c.p)[2:]) for c in dates) - sum(mass4(feb.p)[2:])
    require(
        dist > F("0.01713") and inspect(feb.counts)["by_energy"][100]["must_recode_for_up_to_499"],
        "out-of-region witness",
    )
    print("112 indistinguishable pairs checked. February 11 TV distance >=", float(dist))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    source = arg.add_mutually_exclusive_group(required=True)
    source.add_argument("--date", help="YYYY-MM-DD from the January or February archive")
    source.add_argument("--counts", type=Path, help="JSON array of 128 PHA or 4 label counts")
    source.add_argument("--verify", action="store_true")
    arg.add_argument("--labels-only", action="store_true")
    opt = arg.parse_args()
    if opt.verify:
        verify()
        return
    if opt.date:
        blocks = load(ROOT / "crossyear/blocks.json") + load(BASE / "february/blocks.json")
        counts = next((r["counts"] for r in blocks if r["day"] == opt.date and "counts" in r), None)
        if counts is None:
            arg.error("no available histogram for this date")
    else:
        counts = load(opt.counts)
    if not isinstance(counts, list):
        arg.error("input should be a JSON array")
    try:
        if opt.labels_only and len(counts) == 128:
            if any(type(x) is not int or x < 0 for x in counts):
                arg.error("expected nonnegative integer counts")
            counts = mass4(counts)
        info = inspect(counts)
    except ValueError as exc:
        arg.error(str(exc))
    print(json.dumps(info, default=float, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
