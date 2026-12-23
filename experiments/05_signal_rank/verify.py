"""Reproduce the finite examples in sections S3 and S4 with Python's standard library.

Enumeration verifies particular certificates.
The general bounds for arbitrary K, d, N are proved separately in the text.
"""

from fractions import Fraction as F
from itertools import combinations, product
from math import comb, exp, log2, prod, sqrt


def rank(rows):
    a = [list(map(F, row)) for row in rows]
    r = 0
    for j in range(len(a[0])):
        pivot = next((i for i in range(r, len(a)) if a[i][j]), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        for i in range(r + 1, len(a)):
            ratio = a[i][j] / a[r][j]
            if ratio:
                a[i] = [x - ratio * y for x, y in zip(a[i], a[r])]
        r += 1
        if r == len(a):
            break
    return r


def power(p, q, alpha):
    result = F(0)
    for x in sorted(p, key=lambda x: q[x] / p[x], reverse=True):
        used = min(alpha, p[x])
        result += used * q[x] / p[x]
        alpha -= used
        if not alpha:
            return result
    raise ValueError("Null mass is below the specified test size")


def compress(p, label):
    out = {}
    for x, px in p.items():
        z = label(x)
        out[z] = out.get(z, F(0)) + px
    return out


def sharp_model(k, d, alpha=F(1, 20)):
    """Section 5. Produce one raw point for every possible sign pattern.

    At integer t=1,...,k, evaluate a degree d polynomial with leading
    coefficient -1. Place one root in each gap with a sign change, and
    one on the right if the last sign is positive. Other roots go left.
    """
    assert 2 <= d <= k and 0 < alpha < 1
    scores = {}
    for pattern in product((0, 1), repeat=k):
        roots = [F(2 * i + 1, 2) for i in range(1, k) if pattern[i - 1] != pattern[i]]
        if pattern[-1]:
            roots.append(k + 1)
        if len(roots) > d:
            continue
        roots.extend(range(len(roots) - d, 0))
        values = [-prod(F(i) - r for r in roots) for i in range(1, k + 1)]
        assert all(values) and tuple(int(x > 0) for x in values) == pattern
        scores[pattern] = values
    count = sum(comb(k, j) for j in range(d + 1))
    assert len(scores) == count
    small = min(alpha, 1 - alpha) / (2 * k * count)
    p = dict.fromkeys(scores, small)
    # Fill the margins exactly, preserving positive mass in every region.
    p[(1,) * k] += alpha - count * small
    for j in range(k):
        unit = tuple(int(i == j) for i in range(k))
        p[unit] += alpha - sum(p[x] for x in p if x[j])
    p[(0,) * k] += 1 - sum(p.values())
    assert sum(p.values()) == 1 and min(p.values()) > 0
    rho = F(1, 3) / max(abs(v) for row in scores.values() for v in row)
    alternatives = []
    for j in range(k):
        mu = sum(p[x] * scores[x][j] for x in p)
        q = {x: p[x] * (1 + rho * (scores[x][j] - mu)) for x in p}
        assert min(q.values()) > 0 and sum(q.values()) == 1
        assert sum(p[x] for x in p if x[j]) == alpha
        assert power(p, q, alpha) == sum(q[x] for x in p if x[j])
        assert min(q[x] / p[x] for x in p if x[j]) > max(q[x] / p[x] for x in p if not x[j])
        alternatives.append(q)
    assert rank([[q[x] - p[x] for x in p] for q in alternatives]) == d
    return p, alternatives


def three_lights(independent):
    """Exhaust all codebooks in the weighted lower bound, including 111."""
    words = list(product((0, 1), repeat=3))
    p = {x: F(19 ** (3 - sum(x)), 8000) for x in words}
    if not independent:
        p = {x: F(1, 20) if sum(x) else F(17, 20) for x in words if sum(x) <= 1}
    qs = [{x: p[x] * (19 if x[j] else F(1, 19)) for x in p} for j in range(3)]
    assert rank([[q[x] - p[x] for x in p] for q in qs]) == 3
    assert sum(p.values()) == 1
    assert all(sum(q.values()) == 1 and power(p, q, F(1, 20)) == F(19, 20) for q in qs)
    m = 6 if independent else 3

    def cost(x, y):
        return sum(19 if a else 10 for a, b in zip(x, y) if a != b)

    # Extra answers never hurt, so checking exactly m covers all smaller sizes.
    best = min(
        sum(p[x] * min(cost(x, y) for y in book) for x in p) for book in combinations(words, m)
    )
    lower = F(360, 19) * best / (3 * 29)
    assert best == (F(19, 400) if independent else F(19, 20)), best
    assert lower > F(1, 100)

    def label(x):
        return (1, 1, 0) if x == (1, 1, 1) else x

    null = compress(p, label)
    powers = [power(null, compress(q, label), F(1, 20)) for q in qs]
    assert len(null) == m + 1 and min(powers) >= F(94, 100)
    if independent:
        assert lower == F(3, 290) and powers[-1] == F(94775, 100000)
    print(
        f"Lights, independent={independent}: M*={m + 1}, D_{m} >= {lower}, "
        f"attained powers {[float(b) for b in powers]}"
    )


def common_or_individual(k):
    p = F(1, 20)
    words = list(product((0, 1), repeat=k + 1))
    bg = {x: p ** sum(x) * (1 - p) ** (k + 1 - sum(x)) for x in words}
    reference = None
    for common in (True, False):
        scores, decisions = [], {x: [] for x in words}
        for j in range(1, k + 1):
            i, h = (0, j) if common else (j, 0)
            s = {x: 12 * (x[i] - p) + 3 * (x[h] - p) for x in words}
            q = {x: bg[x] * (1 + s[x]) for x in words}
            assert sum(q.values()) == 1 and min(q.values()) > 0
            assert power(bg, q, p) == F(62, 100)
            dist = compress(bg, lambda x: 1 + s[x])
            if reference is None:
                reference = dist
            assert dist == reference
            scores.append(list(s.values()))
            for x in words:
                assert (1 + s[x] > 4) == bool(x[i])
                decisions[x].append(x[i])
        assert rank(scores) == k
        m = len(set(map(tuple, decisions.values())))
        assert m == (2 if common else 2**k)
        print(f"Equal individual ROC, rank {k}, common={common}: M*={m} (lossless)")

    def h(t):
        return -t * log2(t) - (1 - t) * log2(1 - t)

    assert h(0.05) - h(1 / 450) > 0.2636


def rare_scales():
    """Check one set of sufficient constants, not a practical sample size."""
    a, eps, margin, strength = 0.05, 0.01, 0.003, 5
    r, n1, step, small, large = 0.01, 10**6, 10**12, 1e-6, 1e4
    q1 = (1 - r) / 2
    p0_lower = 1 - a / n1 / (1 - 1 / step)
    assert exp(-strength) < eps - margin
    assert step > (large + small) / small and n1 > large + small
    assert step * r**2 > 1 and p0_lower > 0.5 and n1 * q1 > strength
    upper = a + strength * (
        r / (1 - r)
        + 1 / sqrt(a * (step * r**2 - 1))
        + sqrt(small / a**2 + 1 / large)
        + 1 / (q1 * sqrt(n1 * p0_lower))
    )
    assert upper < 0.24 < 1 - exp(-strength) - eps
    print(
        f"Rank one, missing a scale: power <= {upper:.7f}; "
        f"required >= {1 - exp(-strength) - eps:.7f}"
    )


def moving_threshold():
    grid = list(product((-4, -1, 1, 4), repeat=2))
    p = dict.fromkeys(grid, F(1, 16))
    s = [
        [F(value, 10) for value in row]
        for row in [[x for x, y in grid], [y for x, y in grid], [x + y for x, y in grid]]
    ]
    assert rank(s) == 2
    for threshold in (-1, 1, F(5, 2), 4, F(13, 2)):
        bits = [(x > 2, y > 2, x + y > threshold) for x, y in grid]
        if threshold == 1:
            gap = min(
                abs(val - F(cut, 10)) / 16 for row, cut in zip(s, (2, 2, threshold)) for val in row
            )
            assert len(set(bits)) == 7 and gap / 3 == F(1, 480) > F(2, 1000)
        for row, choices in zip(s, zip(*bits)):
            q = {x: p[x] * (1 + v) for x, v in zip(grid, row)}
            alpha = F(sum(choices), 16)
            assert sum(q.values()) == 1 and min(q.values()) > 0
            assert power(p, q, alpha) == sum(q[x] for x, b in zip(grid, choices) if b)
        print(f"Grid t={threshold}, alpha_3={alpha}, M*={len(set(bits))}")


if __name__ == "__main__":
    for k in range(2, 8):
        for d in range(2, k + 1):
            sharp_model(k, d)
    print("All 21 full-support models attain the formula at alpha=0.05.")
    three_lights(False)
    three_lights(True)
    common_or_individual(6)
    rare_scales()
    moving_threshold()
