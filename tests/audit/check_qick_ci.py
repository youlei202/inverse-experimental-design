"""Audit the 22 joint intervals by inverting binomial tails independently."""

from fractions import Fraction as F
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit.check_qick import get_counts, load, close, ALPHA, EPS


def right(k, n, p):
    # The required endpoints are interior. We sum from k up using the pmf ratio.
    p = float(p)
    term = math.exp(
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )
    total = term
    while k < n and term > 1e-21:
        term *= (n - k) / (k + 1) * p / (1 - p)
        total += term
        k += 1
    return total


def run():
    data = load("observed/iid_bounds.json")
    sample = get_counts("observed/test.csv")
    lo, hi = data["cell_and_tail_lower"], data["cell_and_tail_upper"]
    assert data["event_count"] == 22 and data["family_risk"] == F(1, 50)
    for j, cells in enumerate(sample):
        obs = cells + [sum(cells[:2]), sum(cells[-2:]), sum(cells[-4:])]
        n = sum(cells)
        for z, k in enumerate(obs):
            close(right(k, n, lo[j][z]), 1 / 2200)
            close(right(n - k, n, 1 - hi[j][z]), 1 / 2200)
    for i in range(8):
        dominant = int(i >= 4)
        assert lo[dominant][i] > hi[1 - dominant][i]
    tv = hi[1][10] - lo[0][10]
    close(tv, data["tv_upper"])
    power = []
    for j, label in enumerate(("G", "E")):
        row = data["primary_shared3_and_switch"][label]
        chosen = (0, 1) if j == 0 else (6, 7)
        other = [s for s in range(8) if s not in chosen]
        f0, f1 = [sum(d[z][8 + j] for z in range(2)) / 2 for d in (lo, hi)]
        b, c = lo[j][8 + j], hi[j][8 + j]
        assert row["false_alarm"] == [f0, f1] or all(
            abs(a - t) < F(1, 10**11) for a, t in zip(row["false_alarm"], (f0, f1))
        )
        assert row["power"] == [b, c]

        # Bound both odds using cross-multiplication. NP spends unused size
        # on the largest remaining ratio, after filling the chosen event.
        def odds(s, l, u):
            return 2 * l[j][s] / (l[j][s] + u[1 - j][s])

        min_inside = min(odds(s, lo, hi) for s in chosen)
        max_outside = max(odds(s, hi, lo) for s in other)
        assert max_outside < min_inside
        close(row["gap_upper"], max_outside * (ALPHA - f0))
        assert row["gap_upper"] < EPS
        assert row["certified"] == (f1 <= ALPHA)
        # Uniform lower bound on available power of a size-alpha test.
        if f1 <= ALPHA:
            ratios = [odds(s, lo, hi) for s in other if lo[0][s] + lo[1][s] >= 2 * (ALPHA - f0)]
            bound = b + (ALPHA - f1) * max(ratios)
        else:
            bound = b * ALPHA / f1
        close(bound, row["oracle_lower"])
        power.append(bound)
    lower = min(power) - ALPHA * (1 + tv)
    close(lower, data["all_common_bits_gap_lower"])
    assert lower > EPS
    blocks = load("observed/block_sensitivity.json")
    failures = {q: sum(b[q]["false_alarm"] > ALPHA for b in blocks) for q in ("G", "E")}
    print({"event_count": 22, "lower": float(lower), "excess_false_alarm_blocks": failures})
    bench = load("observed/benchmark.json")["bench"]
    for row in bench.values():
        vals = row["batch_ns_after_warmup"]
        assert len(vals) == 11 and all(x > 0 for x in vals)
        close(F(statistics.median(vals), row["rows"]), row["median_ns_per_row"])


if __name__ == "__main__":
    run()
