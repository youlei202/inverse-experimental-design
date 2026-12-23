"""Exact Neyman–Pearson operating points for IID categorical records.

All probabilities use Fraction. The test is symmetric in the draws. Counts
rather than ordered words index the frozen decision table.
"""

from functools import lru_cache
from fractions import Fraction as F
from math import comb, prod

ZERO, ONE = F(0), F(1)
MAX_CELLS = 25000
MAX_LENGTH = 256
MAX_STATES = 128


def frac(x):
    return x if isinstance(x, F) else F(str(x))


def distribution(rows):
    a = tuple(map(frac, rows))
    if not a or min(a) < 0 or sum(a) != 1:
        raise ValueError("A distribution must be nonnegative and sum to one")
    return a


def cell_count(d, n):
    if not isinstance(n, int) or isinstance(n, bool) or n < 0 or n > MAX_LENGTH:
        raise ValueError(f"Trial count must be an integer in [0,{MAX_LENGTH}]")
    if not 1 <= d <= MAX_STATES:
        raise ValueError(f"Require 1 to {MAX_STATES} cells in the raw or output alphabet")
    return comb(d + n - 1, n)


@lru_cache(maxsize=32)
def counts(d, n):
    size = cell_count(d, n)
    if size > MAX_CELLS:
        raise ValueError(
            f"{size} count outcomes exceed {MAX_CELLS}. "
            "Reduce n or specify a coarser observable before calibration."
        )

    def visit(prefix, m, left, mult):
        if m == 1:
            yield prefix + (left,), mult
        elif left == 0:
            yield prefix + (0,) * m, mult
        else:
            for k in range(left + 1):
                yield from visit(prefix + (k,), m - 1, left - k, mult * comb(left, k))

    return tuple(visit((), d, n, 1))


def count_masses(dist, n):
    rows = counts(len(dist), n)
    powers = [[x**i for i in range(n + 1)] for x in dist]
    for c, k in rows:
        yield k * prod(col[j] for col, j in zip(powers, c) if j)


def cells(p, q, n):
    if len(p) != len(q):
        raise ValueError("Null and alternative must have the same alphabet")
    return tuple(zip(count_masses(p, n), count_masses(q, n)))


def ordered(rows):
    # A null-free event is always taken before a finite likelihood ratio.
    return sorted(((b / a, a, b) for a, b in rows if a), reverse=True)


def fit(rows, alpha):
    """Power, a dual-optimal threshold interval and tie probability at its high end."""
    if not ZERO <= alpha <= ONE:
        raise ValueError("Invalid test size")
    free = sum((b for a, b in rows if not a), ZERO)
    order = ordered(rows)
    left, beta = alpha, free
    for i, (ratio, a, b) in enumerate(order):
        if left <= a:
            beta += left * ratio
            lower = order[i + 1][0] if left == a and i + 1 < len(order) else ratio
            if left == a and i + 1 == len(order):
                lower = ZERO
            # A common tie probability makes the result invariant to the sort order.
            total = sum(v for r, v, _ in order if r == ratio)
            spent = alpha - sum(v for r, v, _ in order if r > ratio)
            return beta, lower, ratio, spent / total
        left -= a
        beta += b
    raise ValueError("Insufficient null mass")


def power(p, q, n, alpha):
    """Maximum power against q for n independent draws under size alpha at p."""
    return fit(cells(distribution(p), distribution(q), n), frac(alpha))[0]


def test_table(p, q, n, alpha):
    """JSON-serializable table, exact rejection probabilities stored as strings."""
    p, q = distribution(p), distribution(q)
    rows = cells(p, q, n)
    _, lo, hi, gamma = fit(rows, frac(alpha))
    probs = []
    for a, b in rows:
        if not a:
            probs.append(ONE if b else ZERO)
        elif b == hi * a:
            probs.append(gamma)
        else:
            probs.append(F(int(b > hi * a)))
    return {
        "n": n,
        "labels": len(p),
        "threshold": str(hi),
        "tie": str(gamma),
        "reject": [
            {"counts": list(c), "prob": str(r)} for (c, _), r in zip(counts(len(p), n), probs) if r
        ],
    }


def apply_table(p, table):
    """Expected rejection probability, integrating any analysis randomization."""
    p = distribution(p)
    if len(p) != table["labels"]:
        raise ValueError("Table and readout do not agree")
    n = table["n"]
    reject = {tuple(r["counts"]): frac(r["prob"]) for r in table["reject"]}
    if len(reject) != len(table["reject"]) or any(
        len(c) != len(p)
        or sum(c) != n
        or any(not isinstance(i, int) or i < 0 for i in c)
        or not 0 <= v <= 1
        for c, v in reject.items()
    ):
        raise ValueError("Invalid count lookup")
    return sum(
        (v * reject.get(c, ZERO) for (c, _), v in zip(counts(len(p), n), count_masses(p, n))), ZERO
    )
