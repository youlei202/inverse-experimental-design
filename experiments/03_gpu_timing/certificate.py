"""Finite readout costs. Rational mass arithmetic and outward dyadic bounds.

Uses only the Python standard library. The upper bounds even grant access to
the entire 32-vector of addresses, but disallow mode, plan and history.
"""

from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import factorial as fac, isqrt, prod
import json
from settings import PLANS

S = 1 << 400
ZERO = F(0)
ONE = F(1)
ALPHA = F(52, 1000)
DELTA = F(2, 1000)


def down(x):
    return x.numerator * S // x.denominator


def up(x):
    return -down(-x)


def power_grid(x, n, upper=False):
    """Integer enclosing S*(x/S)^n in the indicated direction."""
    result = S
    add = S - 1 if upper else 0
    while n:
        if n & 1:
            result = (result * x + add) // S
        x = (x * x + add) // S
        n //= 2
    return result


def sqrt_low(z):
    return isqrt((z.numerator * S * S) // z.denominator)


def parts(n, k=32):
    if n == 0:
        yield ()
    for i in range(min(n, k), 0, -1):
        for v in parts(n - i, i):
            yield (i,) + v


@lru_cache(None)
def law():
    """Enumerate all sorted occupancies, ranking by exact address likelihood."""
    data = []
    for part in parts(32):
        c = Counter(part)
        c[0] = 32 - len(part)
        denom = prod(fac(j) ** v * fac(v) for j, v in c.items())
        multiplicity, rem = divmod(fac(32) ** 2, denom)
        assert not rem
        # The random hot bank has probability 35/128 per lane conditional
        # on its identity, and each other bank has probability 3/128.
        weight = sum(v * 35**j * 3 ** (32 - j) for j, v in c.items())
        data.append((weight, multiplicity, part[0]))
    data.sort(reverse=True)
    res = [(F(count, 32**32), F(count * weight, 32**33 * 4**32), m) for weight, count, m in data]
    assert len(res) == 8349
    assert sum(x for x, y, m in res) == sum(y for x, y, m in res) == 1
    return res


@lru_cache(None)
def tails(m):
    return tuple(sum(a[i] for a in law() if a[2] >= m) for i in (0, 1))


@lru_cache(None)
def split(u):
    """Return hot mass below u and the full list of masses at or above u."""
    left = u
    below = ZERO
    rest = []
    for p, q, _ in law():
        if left == 0:
            rest.append((p, q))
        elif left >= p:
            below += q
            left -= p
        else:
            below += q * left / p
            rest.append((p - left, q * (p - left) / p))
            left = ZERO
    assert left == 0
    return below, rest


def prob_any(z, n):
    if n == 4:
        prob = 1 - (1 - z) ** 4 - 4 * z * (1 - z) ** 3 / 8
        return prob, prob
    return (1 - F(power_grid(up(1 - z), n, True), S), 1 - F(power_grid(down(1 - z), n), S))


def fixed(n):
    _, rate, _, m = next(r for r in PLANS if r[0] == n)
    t = F(rate, 1 << 32)
    p, q = tails(m)
    y = p + t * (q - p)
    a0, a1 = prob_any(p, n)
    b0, b1 = prob_any(y, n)
    assert a1 - a0 < F(1, 10**70) and b1 - b0 < F(1, 10**70)
    assert a1 + DELTA < F(5, 100) and b0 - DELTA > F(96, 100)
    return t, a1, b0, p, q


def forced(n, l, r, multiplier=None):
    """Power upper bound if the ordered recorder misses the open gap (l,r)."""
    t, a, b, p, q = fixed(n)
    v = l + t * (split(l)[0] - l)
    if r == 1:
        assert n == 2
        upper = 1 - (1 - v) ** n * (1 - ALPHA / (1 - l) ** n)
        return upper
    assert 0 <= l < r < 1
    g, after = split(r)
    z = r + t * (g - r)
    # Product affinity for the n-j observations above r is at least
    # the nth power of the one-observation conditional affinity.
    den = (1 - r) * (1 - z)
    h = sum(sqrt_low(x * ((1 - t) * x + t * y) / den) for x, y in after)
    assert 0 < h <= S
    hn = power_grid(h, n)
    # Restrict to zero observations below l. At count j in (l,r)
    # use a lower bound on both masses. The Cauchy bound is monotone
    # in both masses and affinity. Ignoring j>96 weakens the result.
    x = int(power_grid(down(1 - r), n) * multiplier)
    y = power_grid(down(1 - z), n)
    overlap = 0
    for j in range(97):
        rad = S * S * (x + y) ** 2 - 4 * x * y * hn**2
        assert rad >= 0
        # An upward square root, then downward division.
        overlap += max(0, ((x + y) * S - isqrt(rad) - 1) // (2 * S))
        x = int(x * (r - l) * (n - j) / ((1 - r) * (j + 1)))
        y = int(y * (z - v) * (n - j) / ((1 - z) * (j + 1)))
    return 1 + ALPHA * multiplier - F(overlap, S)


def prove():
    cert = {}
    for n, rate, k, m in PLANS:
        t, a, b, p, q = fixed(n)
        cert[n] = dict(
            n=n,
            signal_fraction=float(t),
            cycles=114 + 8 * m,
            p=float(p),
            q=float(q),
            size=float(a),
            power=float(b),
            physical_size_ceiling=float(a + DELTA),
            physical_power_floor=float(b - DELTA),
        )

    def family(name, intervals, required):
        results = []
        for n, l, r, lam in intervals:
            u = forced(n, l, r, lam)
            gap = fixed(n)[2] - u - 2 * DELTA
            assert gap > required, (n, float(gap), name)
            results.append(
                dict(
                    n=n,
                    left=str(l),
                    right=str(r),
                    lam=str(lam),
                    no_cut_ceiling=float(u),
                    physical_ceiling=float(u + DELTA),
                    loss_floor=float(gap),
                )
            )
        assert intervals[0][2] == 1 and intervals[-1][1] == 0
        assert all(i[1] == j[2] for i, j in zip(intervals, intervals[1:]))
        return dict(lower_loss=min(r["loss_floor"] for r in results), rows=results)

    L = F(3, 10**7)
    B = F(1, 1000)
    primary = family(
        "all three",
        [(2, B, ONE, None), (3456, L, B, F(61, 100)), (12288000, ZERO, L, F(13, 10))],
        F(54, 1000),
    )

    def pair(n, z, lam, threshold):
        return family("binary", [(2, z, ONE, None), (n, ZERO, z, lam)], threshold)

    medium = pair(3456, F(32, 100000), F(156, 100), F(94, 1000))
    long = pair(12288000, F(2, 10**6), F(33, 10), F(365, 1000))
    return dict(
        distributions=len(law()),
        plans=list(cert.values()),
        primary=primary,
        additional_binary_bounds=[medium, long],
        arithmetic="Exact rational masses, 400-bit outward rounding for roots and powers",
    )


if __name__ == "__main__":
    print(json.dumps(prove(), indent=2))
