"""Reproduce the weighted context bound without count compression or subset DP."""

import random
import sys
from itertools import product
from fractions import Fraction as F
from math import prod
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ied.bounds import context_bounds, pair_bound, roc_bound
from ied.model import Point
from audit.new_cases import aggregate, beta, masses, NULL, PLANS


def cuts(pt):
    p, q, n, alpha = pt.p, pt.q, pt.n, pt.alpha
    order = set([F(0)])
    for w in product(range(len(p)), repeat=n):
        order.add(prod(q[i] / p[i] for i in w))
    benchmark = beta(p, q, n, alpha)
    valid = []
    for t in sorted(order):
        objective = t * alpha + sum(
            max(F(0), prod(q[i] for i in w) - t * prod(p[i] for i in w))
            for w in product(range(len(p)), repeat=n)
        )
        if objective == benchmark:
            valid.append(t)
    return valid[0], valid[-1]


def partitions(u):
    """Canonical set partitions without prespecifying label count."""
    if u == 1:
        yield (0,)
        return
    for assignment in partitions(u - 1):
        for z in range(max(assignment) + 2):
            yield assignment + (z,)


def independent_context(tasks, fraction):
    d = len(tasks[0].p)
    rows = []
    offset = F(0)
    for t in tasks:
        lo, hi = cuts(t)
        lam = lo + fraction * (hi - lo)
        offset += t.target - lam * t.alpha
        for w in product(range(d), repeat=t.n - 1):
            a, b = prod(t.p[i] for i in w), prod(t.q[i] for i in w)
            rows.append([t.q[i] * b - lam * t.p[i] * a for i in range(d)])
    minimum = [F(100)] * d
    for assignment in partitions(d):
        m = max(assignment) + 1
        groups = [[x for x in range(d) if assignment[x] == z] for z in range(m)]
        score = sum(max(F(0), sum(row[i] for i in grp)) for row in rows for grp in groups)
        minimum[m - 1] = min(minimum[m - 1], (offset - score) / len(tasks))
    return minimum


def deficit(tasks, bit):
    kernel = tuple((F(x), 1 - x) for x in bit)
    return max(
        t.target - beta(aggregate(t.p, kernel), aggregate(t.q, kernel), t.n, t.alpha) for t in tasks
    )


def check_contexts():
    cases = [[Point(masses(NULL), masses(v), n, a, h - F(1, 100)) for (v, n, a, h) in PLANS]]
    rng = random.Random(7731)
    for _ in range(10):
        d = rng.randrange(2, 5)
        p = masses([rng.randrange(1, 21) for _ in range(d)])
        group = []
        for j in range(3):
            q = masses([rng.randrange(1, 21) for _ in range(d)])
            n = 1 if j < 2 else rng.randrange(2, 4)
            a = F(1, 5)
            group.append(Point(p, q, n, a, beta(p, q, n, a) - F(1, 100)))
        cases.append(group)
    for group in cases:
        d = len(group[0].p)
        actual = context_bounds(group, SimpleNamespace(context_dim=d, context_work=10**6))
        reference = [independent_context(group, F(num, 20)) for num in (5, 7, 10, 13, 15)]
        assert [x[0] for x in actual] == [max(v) for v in zip(*reference)]
        pair = pair_bound(group)
        for bit in product((F(0), F(1, 2), F(1)), repeat=d):
            gap = deficit(group, bit)
            assert actual[1][0] <= gap
            assert pair is None or pair <= gap
    return len(cases)


def check_collinear():
    p, q = masses((1, 2, 3)), masses((2, 2, 2))
    r = tuple(2 * a - b for a, b in zip(p, q))
    s = tuple((a + 2 * b) / 3 for a, b in zip(p, q))
    tasks = [
        Point(p, v, n, a, beta(p, v, n, a) - F(2, 100))
        for v, n, a in [(p, 1, F(1, 2)), (q, 2, F(1, 4)), (r, 3, F(1, 5)), (s, 1, F(1, 8))]
    ]
    lo, hi, bit, _ = roc_bound(tasks, F(1, 10**7), 1000)
    assert hi == deficit(tasks, bit)
    assert hi - lo <= F(1, 10**7)
    grid = product((F(i, 8) for i in range(9)), repeat=len(p))
    assert min(deficit(tasks, b) for b in grid) >= lo
    return float(lo), float(hi)


if __name__ == "__main__":
    print(dict(context_sets=check_contexts(), collinear_gap=check_collinear()))
