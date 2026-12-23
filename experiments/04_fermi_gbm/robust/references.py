"""Sharp sample requirements under type-conditional size control.

The two extra encoders are illustrative January-only constructions. They
are not part of the transfer experiment. No new February scores are computed.
"""

import csv
import io
import sys
from fractions import Fraction as F
from math import comb

from designs import DESIGNS, TABLES, probability
from evaluate import (
    ALPHA,
    RESULTS,
    ENERGIES,
    SIGNALS,
    cases,
    category_probabilities,
    dot,
    require,
)
from policy import CODES, rank_probability
from review import inserted


def collapse(a, keys, k):
    total = [0] * k
    for label, v in zip(keys, a, strict=True):
        total[label] += v
    return tuple(total)


def priority(a, order):
    part = tuple(a[i] for i in order)
    return part + (sum(a) - sum(part),)


def ranks(n, m):
    r = category_probabilities(n, m)
    require(r == tuple(inserted(n, m)), "independent order statistic")
    return r


def upper(n, s, order, m):
    """Dominant conditional order at B, followed by a conservative tail bound."""
    require(min(n) > m and len(set(order)) == len(order), "support")
    rest = set(range(len(n)))
    for i in order:
        rest.remove(i)
        require(all(s[i] / n[i] >= s[h] / (n[h] - m) for h in rest), "order not separated")
    ns, ss = priority(n, order), priority(s, order)
    require(ns[-1] > 0, "empty tail")
    probs = ranks(ns, m)
    # A target from the unranked remainder can only win if fewer than
    # (m+1)*alpha controls lie in the prefix.
    N = sum(n)
    K = N - ns[-1]
    tail = F(sum(comb(K, h) * comb(N - K, m - h) for h in range(m // 20 + 1)), comb(N, m))
    bound = (ALPHA + dot(ss[:-1], probs[:-1]) + ss[-1] * tail) / 2
    require(bound < F(3, 10), "missing lower bound")
    return bound


def evaluate():
    data = cases()
    B = next(c for c in data if c.day == "2026-01-20")
    require(TABLES[4] == CODES, "changed four-label rule")
    for j in ENERGIES:
        for i in range(4):
            for counts in [[0, 1, 2, 3] * 63, [3] * 98, [], [0] * 9 + [1, 2]]:
                require(probability(4, j, i, counts) == rank_probability(j, i, counts), "tie rule")
    raw = (33, 32, 34, 31, 35, 30, 36, 29, 16, 28, 17, 37, 15, 18, 14, 19, 13, 27)
    cap = upper(B.counts, SIGNALS[0], raw, 87)
    print("Any conditionally valid rule with <=87 controls, raw upper", float(cap))
    rows = []
    for k, (m, groups, orders) in DESIGNS.items():
        tab = TABLES[k]
        require(set(tab) == set(range(k)), "labels")
        n = collapse(B.counts, tab, k)
        signals = [collapse(s, tab, k) for s in SIGNALS]
        order = {4: (1, 3, 0), 8: (1, 2, 3, 4, 0), 13: (1, 2, 3, 4, 5, 6, 7, 8, 0)}[k]
        bound = upper(n, signals[0], order, m - 1)
        results = []
        for c in data:
            hist = collapse(c.counts, tab, k)
            for i, energy in enumerate(ENERGIES):
                n = priority(hist, orders[i])
                s = priority(signals[i], orders[i])
                power = (ALPHA + dot(s, ranks(n, m))) / 2
                require(power >= c.target[i], "failed upper construction")
                if k == 4:
                    require(c.ranks(i, m)[0]["power"] == power, "four-label disagreement")
                row = {
                    "labels": k,
                    "controls": m,
                    "total_bits": (k - 1).bit_length() * (1 + m),
                    "day": c.day,
                    "energy": energy,
                    "power": power,
                    "loss": c.beta[i] - power,
                    "B50_upper_with_one_less": bound,
                }
                results.append(row)
        print(
            k,
            "labels,",
            m,
            "controls, B50 bound with one fewer",
            float(bound),
            "minimum power",
            float(min(r["power"] for r in results)),
            "maximum loss",
            float(max(r["loss"] for r in results)),
        )
        rows.extend(results)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: format(float(v), ".14g") if isinstance(v, F) else v for k, v in row.items()}
        )
    dest = RESULTS / "robust" / "references.csv"
    if "--create" in sys.argv:
        with dest.open("x") as stream:
            stream.write(out.getvalue())
    else:
        require(dest.read_text() == out.getvalue(), "reference certificates changed")


if __name__ == "__main__":
    evaluate()
