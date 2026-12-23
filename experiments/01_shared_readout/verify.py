"""Check the three-level detector in Fig. 1 with standard-library rational arithmetic.

The extra eight-band counts are derived from doi:10.5281/zenodo.6611420.
All optimizations condition on the tabulated frequencies. No sampling uncertainty
or frozen transfer to a new run is assessed.
"""

import csv
from fractions import Fraction as F
from itertools import product
from math import comb, prod
from pathlib import Path


def normalize(counts):
    total = sum(counts)
    return tuple(F(c, total) for c in counts)


def raw_power(p, q, n, alpha):
    """Optimal randomized test for n independent observations, p the null."""
    cells = []
    for word in product(range(len(p)), repeat=n):
        a = prod(p[i] for i in word)
        b = prod(q[i] for i in word)
        cells.append((b / a, a))
    left, power = alpha, F(0)
    for ratio, mass in sorted(cells, reverse=True):
        take = min(left, mass)
        power += take * ratio
        left -= take
        if not left:
            return power
    raise ArithmeticError("Insufficient null mass")


def binary_power(x, y, n, alpha):
    """Power of the upper-tail test, including zero null mass at x=0."""
    assert 0 <= x <= y <= 1
    left, power = alpha, F(0)
    for k in range(n, -1, -1):
        a = comb(n, k) * x**k * (1 - x) ** (n - k)
        b = comb(n, k) * y**k * (1 - y) ** (n - k)
        if a >= left:
            return power + b * left / a
        power += b
        left -= a
    raise ArithmeticError("Insufficient null mass")


def vertices(p, q):
    """Single-observation ROC in decreasing order of q/p."""
    x = y = F(0)
    yield x, y
    for i in sorted(range(len(p)), key=lambda i: q[i] / p[i], reverse=True):
        x, y = x + p[i], y + q[i]
        yield x, y


def minimize_loss(p, q, alpha, reference, tol=F(1, 10**10), *, xmin=F(0), xmax=F(1)):
    """Enclose the smallest worst shortfall from the target powers by length.

    On a straight ROC segment from (a,c) to (b,d), testing Bin(n,a)
    against Bin(n,d) gives an upper bound on power anywhere on the segment.
    Thus even an interval with a very narrow optimum cannot be skipped.
    """

    def loss(x, y):
        return max(target - binary_power(x, y, n, alpha) for n, target in reference.items())

    points = list(vertices(p, q))
    assert 0 <= xmin < xmax <= 1
    todo = []
    for (a, c), (b, d) in zip(points, points[1:]):
        lo, hi = max(a, xmin), min(b, xmax)
        if lo < hi:
            slope = (d - c) / (b - a)
            todo.append(((lo, c + slope * (lo - a)), (hi, c + slope * (hi - a))))
    best, cut = min((loss(x, y), x) for segment in todo for x, y in segment)
    while todo:
        (a, c), (b, d) = todo.pop()
        if loss(a, d) >= best - tol:
            continue
        mid = ((a + b) / 2, (c + d) / 2)
        best, cut = min((best, cut), (loss(*mid), mid[0]))
        todo.extend([((a, c), mid), (mid, (b, d))])
    return best - tol, best, cut


def interval(lo, hi):
    """Outward rounding in percentage points."""
    scale = 10**6
    left = (lo * 100 * scale) // 1
    right = -((-hi * 100 * scale) // 1)
    return f"[{left / scale:.6f}, {right / scale:.6f}]"


def check_detector():
    p, q = normalize([80, 16, 4]), normalize([10, 40, 50])
    alpha = F(1, 25)
    full = {n: raw_power(p, q, n, alpha) for n in (1, 2)}
    assert full == {1: F(1, 2), 2: F(81, 100)}
    lo, hi, x = minimize_loss(p, q, alpha, full, tol=F(1, 10**12))
    assert F("0.26742584876") < lo <= hi < F("0.26742584877")
    print(f"Detector, 4%: {interval(lo, hi)} pp, x={float(x):.10f}")
    alpha = F(1, 20)
    full = {n: raw_power(p, q, n, alpha) for n in (1, 2)}
    assert full == {1: F("0.525"), 2: F("0.825625")}
    lo, hi, x = minimize_loss(p, q, alpha, full, tol=F(1, 10**12))
    assert F("0.24467315") < lo <= hi < F("0.24467316")
    assert full[1] - binary_power(p[2], q[2], 1, alpha) < F("0.02")
    assert full[2] - binary_power(1 - p[0], 1 - q[0], 2, alpha) == F("0.01")
    print(f"Detector, 5%: {interval(lo, hi)} pp, x={float(x):.10f}")


def check_lund(part, p, q):
    alpha, tolerance = F(1, 20), F(1, 50)
    full = {n: raw_power(p, q, n, alpha) for n in (2, 3)}
    one_bit = {n: minimize_loss(p, q, alpha, {n: full[n]}) for n in full}
    fixed = minimize_loss(p, q, alpha, full)

    def loss(n, groups):
        def aggregate(law):
            return [sum(law[i - 1] for i in group) for group in groups]

        assert sorted(i for group in groups for i in group) == list(range(1, 9))
        return full[n] - raw_power(aggregate(p), aggregate(q), n, alpha)

    switch = [loss(2, [(2, 8), (1, 3, 4, 5, 6, 7)]), loss(3, [(8,), (1, 2, 3, 4, 5, 6, 7)])]
    three = [loss(n, [(1, 2, 3), (4, 5, 6, 7), (8,)]) for n in full]
    assert max(switch + three) < tolerance < fixed[0]
    assert fixed[2] == p[7]  # The feasible endpoint checked here reports band 8.
    print(
        f"{part:>6}  optimal separate losses {interval(*one_bit[2][:2])} "
        f"{interval(*one_bit[3][:2])}  fixed {interval(*fixed[:2])}"
    )
    print(
        "        explicit switches %.6f %.6f    fixed 3 labels %.6f %.6f"
        % tuple(float(100 * v) for v in switch + three)
    )
    if part == "pooled":
        print("        full power (%)", *(round(float(100 * v), 7) for v in full.values()))
        print("        separate optimal cuts", *(round(float(v[2]), 8) for v in one_bit.values()))
        print("        common cut", float(fixed[2]))
        for n, limits in [(2, {"xmax": F("0.17")}), (3, {"xmin": F("0.145")})]:
            lo, hi, _ = minimize_loss(p, q, alpha, {n: full[n]}, **limits)
            assert lo > tolerance
            print(f"        n={n}, {limits}, minimum loss {interval(lo, hi)}")
        # All settings passing even the largest tolerance in the plot are shown.
        for n in full:
            for limits in ({"xmax": F("0.1")}, {"xmin": F("0.3")}):
                lo, _, _ = minimize_loss(p, q, alpha, {n: full[n]}, **limits)
                assert lo > F("0.03")
        # A harder plan can mask the cost of fixing the rule in the worst loss.
        full[4] = raw_power(p, q, 4, alpha)
        fourth = minimize_loss(p, q, alpha, {4: full[4]})
        extended = minimize_loss(p, q, alpha, full)
        assert fourth[0] > max(v[1] for v in one_bit.values())
        assert extended[1] - fourth[0] <= F(1, 10**10)
        print(
            "        n=4 only", interval(*fourth[:2]), "n=2,3,4 together", interval(*extended[:2])
        )


def main():
    check_detector()
    with (Path(__file__).resolve().parents[2] / "data/lund_counts.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))
    print("Lund, 5%: all losses in percentage points, n=2 then n=3.")
    for part in ("pooled", "train", "1", "2", "3", "4"):
        subset = [r for r in rows if r["part"] == part]
        assert [int(r["band"]) for r in subset] == list(range(8))
        check_lund(part, *(normalize([int(r[key]) for r in subset]) for key in ("q", "p")))


if __name__ == "__main__":
    main()
