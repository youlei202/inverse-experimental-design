"""Small rational inequalities for a continuum of backgrounds. Uses January only.

Neither the February observations nor pass/fail results are inputs. The same
four-label encoder and both decision rules are held fixed throughout.
"""

import csv
import io
import sys
from fractions import Fraction as F
from functools import lru_cache
from math import comb

from evaluate import (
    ALPHA,
    RESULTS,
    EPS,
    FLOOR,
    SIGNALS,
    cases,
    category_probabilities,
    dot,
    require,
)
from policy import GUARD, mass4

# (NP multiplier, negative slope of an affine bound). Any pair is valid
# with multiplier >= 1/2 and negative slope parameter >= 0.
PAIRS = [
    [
        (120, 0),
        (150, 200),
        (170, 230),
        (275, 360),
        (295, 380),
        (340, 420),
        (370, 450),
        (385, 460),
        (500, 540),
    ],
    [(215, 0), (250, 250), (265, 260), (275, 270), (275, 280)],
]
N_MIN = 10**6
SCALE = 10**6
ERR = F(3, 100)
LOW = GUARD / (1 + ERR)
STEP = F(1, 10000)


def lines(data, j, x, delta):
    """For all p within delta of conv(data), v_j(p) <= intercept - g*p(core)."""
    out = []
    for a, b in PAIRS[j]:
        lam, g = F(a, 100), F(b, 100)
        require(lam >= F(1, 2) and g >= 0, "dual prices")
        intercept = max(
            ALPHA * lam
            + g * xi
            + sum(max(0, q - lam * p) for q, p in zip(c.q[j], c.p, strict=True))
            for xi, c in zip(x, data, strict=True)
        )
        out.append((lam, g, intercept + (lam - F(1, 2) + g) * delta))
    return out


def round_up(x):
    return -(-x * SCALE // 1)


@lru_cache(maxsize=4096)
def integral(k):
    """Alternative binomial formula, from E[X 1(X < 25)] by size bias."""

    def cdf(n, last):
        return F(sum(comb(n, i) * k**i * (SCALE - k) ** (n - i) for i in range(last + 1)), SCALE**n)

    return F(k, SCALE) * cdf(499, 23) + ALPHA * (1 - cdf(500, 24))


@lru_cache(maxsize=4096)
def iid_lower(j, top, both):
    require(0 < top < both < SCALE, "valid dominating probabilities")
    pr = category_probabilities((top, both - top, SCALE - both), 499, True)
    left, right = integral(top), integral(both)
    direct = (
        left * SCALE / top,
        (right - left) * SCALE / (both - top),
        (ALPHA - right) * SCALE / (SCALE - both),
    )
    require(pr == direct, "binomial formula disagreement")
    p = mass4(SIGNALS[j])
    return (ALPHA + dot(pr, (p[1 + j], p[3], 1 - p[1 + j] - p[3]))) / 2


def check(data, j, delta, rank):
    k = j + 1
    s = mass4(SIGNALS[j])
    p = [mass4(c.p) for c in data]
    x = [pi[k] for pi in p]
    ratios = [pi[3] / pi[k] for pi in p]
    # Simple outward rounding can only enlarge the certified interval.
    rlo, rhi = min(ratios) * 1000 // 1, -(-max(ratios) * 1000 // 1)
    rlo, rhi = F(rlo, 1000), F(rhi, 1000)
    caps = lines(data, j, x, delta)
    start, stop = min(x) - delta, max(x) + delta
    require(0 < start < stop < 1, "invalid domain")
    intervals = []
    lo = start
    while lo < stop:
        hi = min(stop, lo + STEP)
        yl = rlo * (lo - delta) - delta
        yu = rhi * (hi + delta) + delta
        require(0 < yl < yu < 1 - hi, "invalid shoulder range")
        top = both = None
        if rank:
            inflate = F(N_MIN, N_MIN - 498)
            top = round_up(hi * inflate)
            both = round_up((hi + yu) * inflate)
            power = iid_lower(j, top, both)
        else:
            power = (
                min(LOW, lo + yl) + s[k] * min(1, LOW / hi) + s[3] * min(1, max(0, LOW - hi) / yu)
            ) / 2
        lam, g, cap = min(caps, key=lambda row: row[2] - lo * row[1])
        upper = cap - g * lo
        require(
            power >= FLOOR and upper - power <= EPS,
            f"region failure {rank} {j} {float(lo)} {float(power)} {float(upper - power)}",
        )
        intervals.append(
            {
                "method": "rank499" if rank else "calibrated",
                "energy": (50, 100)[j],
                "x_lo": lo,
                "x_hi": hi,
                "y_lo": yl,
                "y_hi": yu,
                "lam": lam,
                "g": g,
                "iid_top": top,
                "iid_both": both,
                "lower_power": power,
                "upper_full": upper,
                "upper_loss": upper - power,
            }
        )
        lo = hi
    return intervals


def main():
    data = cases()
    require(len(data) == 56 and min(c.n for c in data) >= N_MIN, "reference archive")
    require(
        all(s[59] == 0 for s in SIGNALS)
        and SIGNALS[0][49] != SIGNALS[1][49]
        and min(c.p[59] for c in data) > F(1, 1000),
        "two independent directions",
    )
    B = max(data, key=lambda c: mass4(c.p)[1])
    require(B.day == "2026-01-20", "largest 50-keV core mass")
    x = mass4(B.p)[1]
    sharp = LOW * mass4(SIGNALS[0])[1] / (2 * FLOOR - LOW) - x
    # Increase the core by sharp, transfer from the residual label, and
    # overestimate the core by 3%. The error can be offset on label 0.
    z = mass4(B.p)[0] - sharp
    require(GUARD / (1 - ERR) == ALPHA and 0 < sharp < 1 and LOW < x + sharp < z, "adversary")
    require(LOW * (1 + mass4(SIGNALS[0])[1] / (x + sharp)) == 2 * FLOOR, "exact endpoint")
    rows = []
    for rank, delta in [(False, sharp), (True, F(1, 1000))]:
        for j in (0, 1):
            values = check(data, j, delta, rank)
            rows.extend(values)
            print(
                values[0]["method"],
                values[0]["energy"],
                len(values),
                "intervals, TV",
                float(delta),
                "power >=",
                float(min(r["lower_power"] for r in values)),
                "loss <=",
                float(max(r["upper_loss"] for r in values)),
            )
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow(
            {k: format(float(v), ".14g") if isinstance(v, F) else v for k, v in r.items()}
        )
    dest = RESULTS / "robust" / "region.csv"
    if "--create" in sys.argv:
        with dest.open("x") as stream:
            stream.write(out.getvalue())
    else:
        require(dest.read_text() == out.getvalue(), "region certificates changed")


if __name__ == "__main__":
    main()
