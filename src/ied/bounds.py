"""Lower certificates on the worst power deficit, valid for randomized sensors."""

from fractions import Fraction as F
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations
from math import comb
from .testing import ZERO, ONE, cells, fit, power, cell_count


def binary_power(x, y, n, alpha):
    """Power on the upper tail of Bin(n, x) versus Bin(n, y), x <= y."""
    if not ZERO <= x <= y <= ONE:
        raise ValueError("Inconsistent binary ROC")
    if n == 1:
        if alpha < x:
            return alpha * y / x
        return y + (alpha - x) * (1 - y) / (1 - x) if x < ONE else ONE
    beta, left = ZERO, alpha
    for k in range(n, -1, -1):
        mass = comb(n, k) * x**k * (1 - x) ** (n - k)
        alt = comb(n, k) * y**k * (1 - y) ** (n - k)
        if mass and left <= mass:
            return beta + alt * left / mass
        beta += alt
        left -= mass
    return beta


def roc_bound(points, tol, max_nodes):
    """Enclose the optimum over ALL two-label channels for collinear signals.

    Row 1 is oriented toward the first informative alternative. Negative
    multiples of that score use the complementary row as the upper tail.
    """
    p = points[0].p
    vectors = [tuple(b - a for a, b in zip(p, v.q)) for v in points]
    base = next((v for v in vectors if any(v)), vectors[0])
    active = next((i for i, t in enumerate(base) if t), None)
    if active is not None:
        slopes = [v[active] / base[active] for v in vectors]
        if any(tuple(r * b for b in base) != v for v, r in zip(vectors, slopes)):
            return None
    else:
        slopes = [ZERO] * len(points)

    def loss(a, c, b, d):
        # c, d are the base probability increments at background a and b.
        return max(
            v.target
            - (
                binary_power(a, b + k * d, v.n, v.alpha)
                if k > 0
                else binary_power(1 - b, 1 - a - k * c, v.n, v.alpha)
                if k < 0
                else v.alpha
            )
            for v, k in zip(points, slopes)
        )

    order = sorted(range(len(p)), key=lambda i: base[i] / p[i], reverse=True)
    a = c = ZERO
    best, cut = loss(a, c, a, c), ZERO
    queue = []
    for i in order:
        b, d = a + p[i], c + base[i]
        best, cut = min((best, cut), (loss(b, d, b, d), b))
        heappush(queue, (loss(a, c, b, d), a, c, b, d))
        a, c = b, d
    steps = 0
    while queue and queue[0][0] < best - tol and steps < max_nodes:
        _, a, c, b, d = heappop(queue)
        u, v = (a + b) / 2, (c + d) / 2
        best, cut = min((best, cut), (loss(u, v, u, v), u))
        heappush(queue, (loss(a, c, u, v), a, c, u, v))
        heappush(queue, (loss(u, v, b, d), u, v, b, d))
        steps += 1
    low = min(best, queue[0][0]) if queue else best
    remaining = cut
    bit = [ZERO] * len(p)
    for i in order:
        taken = min(remaining, p[i])
        bit[i] = taken / p[i]
        remaining -= taken
    return low, best, tuple(bit), steps


def pair_bound(points):
    """Two one-shot tasks sharing a size, allowing all randomized channels."""
    best = None
    for x, y in combinations(points, 2):
        if x.n != 1 or y.n != 1 or x.alpha != y.alpha:
            continue
        mid = tuple((a + b) / 2 for a, b in zip(x.q, y.q))
        same = (x.target + y.target) / 2 - power(x.p, mid, 1, x.alpha)
        opposite = min(x.target, y.target) - min(ONE, 2 * x.alpha)
        lower = min(same, opposite)
        best = lower if best is None else max(best, lower)
    return best


def subset_min_cost(cost, d):
    """Minimum total cell cost for each exact number of nonempty blocks."""

    @lru_cache(maxsize=None)
    def split(mask):
        # Position m-1 gives minimum cost over partitions into m cells.
        if not mask:
            return (ZERO,)
        acc = [None] * mask.bit_count()
        acc[0] = cost[mask]
        anchor = mask & -mask
        rest = mask ^ anchor
        sub = rest
        while sub:
            fixed = cost[mask ^ sub]
            for i, value in enumerate(split(sub), 1):
                candidate = value + fixed
                if acc[i] is None or candidate < acc[i]:
                    acc[i] = candidate
            sub = (sub - 1) & rest
        return tuple(acc)

    result = split((1 << d) - 1)
    split.cache_clear()
    return result


def subset_sums(p):
    out = [ZERO]
    for x in p:
        out += [a + x for a in out]
    return out


def context_bounds(points, model):
    """A genie reveals draws 2...n. Remove the residual size term at an NP dual.

    Given the decoder, optimizing a weighted cost permits a deterministic
    encoder for the remaining draw. Optimal answers for every cell/context
    take the sign of the aggregate margin, so subset DP suffices.
    """
    d = len(points[0].p)
    if d > model.context_dim or d <= 1:
        return None
    if sum(cell_count(d, v.n - 1) for v in points) * 2**d > model.context_work:
        return None
    data = [
        (
            v,
            cells(v.p, v.q, v.n - 1),
            fit(cells(v.p, v.q, v.n), v.alpha)[:3],
            subset_sums(v.p),
            subset_sums(v.q),
        )
        for v in points
    ]
    fractions = [F(1, 2)]
    if any(lo != hi for _, _, (_, lo, hi), _, _ in data):
        fractions.extend([F(1, 4), F(7, 20), F(13, 20), F(3, 4)])
    best = [(-ONE, None)] * d
    for t in fractions:
        cost = [ZERO] * (1 << d)
        offset = ZERO
        for v, other, (full, lo, hi), p, q in data:
            thresh = lo + t * (hi - lo)
            offset += v.target - thresh * v.alpha
            for mask in range(1, 1 << d):
                cost[mask] -= sum(max(ZERO, q[mask] * b - thresh * p[mask] * a) for a, b in other)
        for i, c in enumerate(subset_min_cost(cost, d)):
            val = (offset + c) / len(points)
            if best[i][1] is None or val > best[i][0]:
                best[i] = (val, t)
    return best
