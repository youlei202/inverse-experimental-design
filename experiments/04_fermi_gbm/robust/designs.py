"""Candidate and reference label rules for the January GBM backgrounds."""

from fractions import Fraction as F

if __package__:
    from .policy import ALPHA, ENERGIES, require_integer
else:
    from policy import ALPHA, ENERGIES, require_integer


# One-based labels, label 0 collects the rest. The two tuples list labels in
# descending priority. Labels outside a priority list tie for last.
DESIGNS = {
    4: (
        234,
        ((31, 32, 33, 34), (47, 48, 49, 50, 51, 52, 53), (30, 35, 36, 45, 46)),
        ((1, 3), (2, 3)),
    ),
    8: (
        97,
        ((33, 32), (34,), (31,), (35, 30), (50, 49, 51, 48), (52, 47), (53, 46, 45)),
        ((1, 2, 3, 4), (5, 6, 7)),
    ),
    13: (
        88,
        (
            (33,),
            (32,),
            (34,),
            (31,),
            (35,),
            (30,),
            (36,),
            (29,),
            (50, 49, 51, 48),
            (52, 47),
            (53, 46),
            (45, 41),
        ),
        (tuple(range(1, 9)), (9, 10, 11, 12)),
    ),
}


def lut(groups):
    row = [0] * 128
    for i, group in enumerate(groups, 1):
        for x in group:
            if not 0 <= x < 128 or row[x]:
                raise ValueError("invalid or overlapping group")
            row[x] = i
    return tuple(row)


TABLES = {k: lut(g) for k, (m, g, priority) in DESIGNS.items()}


def encode(k, channel):
    """Map a raw PHA channel to one of k labels, for k = 4, 8 or 13."""
    return TABLES[k][require_integer(channel, 128)]


def probability(k, energy, candidate, controls):
    """Randomized rejection rate for one label and its distinct reference labels."""
    order = DESIGNS[k][2][ENERGIES.index(energy)]

    def score(y):
        y = require_integer(y, k)
        return order.index(y) if y in order else len(order)

    i = score(candidate)
    values = [score(y) for y in controls]
    above = sum(x < i for x in values)
    ties = 1 + values.count(i)
    return max(F(0), min(F(1), (ALPHA * (1 + len(values)) - above) / ties))
