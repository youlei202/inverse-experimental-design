"""Exact finite-population evaluation of one target and its controls."""

from fractions import Fraction as F
from math import comb
from pathlib import Path
import json
from functools import lru_cache

from policy import ALPHA, ENERGIES, CORE, SHOULDER, mass4, calibrated_test

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "data/fermi_gbm"
BASE = ROOT / "robust"
RESULTS = REPO / "results/fermi_gbm"
FLOOR = F(3, 10)
EPS = F(1, 20)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_float=F)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def distribution(a):
    s = sum(a)
    require(min(a) >= 0 and s > 0, "invalid mass")
    return tuple(F(x) / s for x in a)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), F(0))


def mix(p, s):
    return tuple((x + y) / 2 for x, y in zip(p, s, strict=True))


def project(p, lut):
    return tuple(dot(p, col) for col in zip(*lut, strict=True))


def np_rule(p, q, alpha=ALPHA):
    """Knapsack solution and a supporting likelihood ratio. Empty cells allowed."""
    h = [F(0)] * len(p)
    rem = alpha
    slope = F(0)
    for i in sorted(
        range(len(p)), key=lambda i: (p[i] == 0, q[i] / p[i] if p[i] else 0), reverse=True
    ):
        if not p[i]:
            h[i] = F(q[i] > 0)
            continue
        if not rem:
            break
        h[i] = min(F(1), rem / p[i])
        rem -= h[i] * p[i]
        slope = q[i] / p[i]
    value = dot(q, h)
    require(
        value == alpha * slope + sum(max(0, y - slope * x) for x, y in zip(p, q, strict=True)),
        "dual gap",
    )
    return value, tuple(h), slope


MODEL = load(ROOT / "fermi/frozen.json")
require([r["source_keV"] for r in MODEL["source"]["profiles"]] == list(ENERGIES), "response order")
SIGNALS = tuple(distribution(row["probabilities"]) for row in MODEL["source"]["profiles"])
OLD = tuple(distribution(row) for row in MODEL["rules"]["joint3"]["lut"])
OLD_TESTS = tuple(tuple(F(v) for v in h) for h in MODEL["rules"]["joint3"]["decoder"])


class Case:
    def __init__(self, row):
        self.day = row["day"]
        self.counts = tuple(row["counts"])
        self.n = sum(self.counts)
        require(
            len(self.counts) == 128
            and self.n == row["events"]
            and all(type(c) is int and c >= 0 for c in self.counts),
            "counts",
        )
        self.p = distribution(self.counts)
        self.q = tuple(mix(self.p, s) for s in SIGNALS)
        self.opt = [np_rule(self.p, q) for q in self.q]
        self.beta = tuple(r[0] for r in self.opt)
        self.target = tuple(max(FLOOR, b - EPS) for b in self.beta)
        self.gamma = tuple(2 * b - ALPHA for b in self.target)
        avg = np_rule(self.p, mix(*self.q))[0]
        self.binary_bound = min(sum(self.beta) / 2 - avg, min(self.beta) - 2 * ALPHA)

    def metrics(self, i, fa, det):
        loss = self.beta[i] - det
        return dict(fa=fa, power=det, loss=loss, passes=fa <= ALPHA and det >= self.target[i])

    def score(self, i, h):
        return self.metrics(i, dot(self.p, h), dot(self.q[i], h))

    def fixed_old(self, i):
        return self.score(i, [dot(r, OLD_TESTS[i]) for r in OLD])

    def best_on(self, i, lut):
        p, q = project(self.p, lut), project(self.q[i], lut)
        v, h, _ = np_rule(p, q)
        return self.metrics(i, dot(p, h), v), h

    def four(self, i, budget=None):
        p, q = mass4(self.p), mass4(self.q[i])
        h = (
            calibrated_test(ENERGIES[i], p)
            if budget is None
            else calibrated_test(ENERGIES[i], p, budget)
        )
        return self.metrics(i, dot(p, h), dot(q, h)), h

    def ranks(self, i, m, replace=False):
        order = CORE[ENERGIES[i]]
        counts = mass4(self.counts)
        source = mass4(SIGNALS[i])
        n = (counts[order], counts[SHOULDER], self.n - counts[order] - counts[SHOULDER])
        s = (source[order], source[SHOULDER], 1 - source[order] - source[SHOULDER])
        probs = category_probabilities(n, m, replace)
        return self.metrics(i, ALPHA, (ALPHA + dot(s, probs)) / 2), probs


@lru_cache(maxsize=2048)
def clipped(N, K, n, replace):
    """E[min(1/20,X/n)] for X successes in n draws from K of N."""
    require(0 <= K <= N and n >= 1 and (replace or n <= N), "invalid sample")
    if not K:
        return F(0)
    if K == N:
        return ALPHA

    # Short lower tail only. Compute the common denominator once.
    def weight(x):
        if replace:
            return comb(n, x) * K**x * (N - K) ** (n - x)
        return comb(K, x) * comb(N - K, n - x)

    tail = sum((n - 20 * x) * weight(x) for x in range((n - 1) // 20 + 1))
    return ALPHA - F(tail, 20 * n * (N**n if replace else comb(N, n)))


def category_probabilities(counts, m, replace=False):
    """Rejection by injected tier, averaged over controls before insertion."""
    N = sum(counts)
    require(m >= 0 and (replace or m < N), "too many controls")
    n = m + 1
    results = []
    prefix = 0
    for c in counts:
        # Without replacement, insert one extra marked object into this tier.
        # With replacement, size-biasing the corresponding multinomial gives
        # the same difference with the original population proportions.
        extra = int(not replace or not c)
        if replace and not c:
            # At zero probability, the inserted rank follows a binomial prefix.
            prob = sum(
                F(comb(m, k) * prefix**k * (N - prefix) ** (m - k), N**m)
                * min(1, max(0, ALPHA * n - k))
                for k in range(min(m, (n - 1) // 20) + 1)
            )
        else:
            hi = clipped(N + extra, prefix + c + extra, n, replace)
            lo = clipped(N + extra, prefix, n, replace)
            prob = (hi - lo) * F(N + extra, c + extra)
        require(0 <= prob <= 1, "bad rank probability")
        results.append(prob)
        prefix += c
    return tuple(results)


def joint(ms):
    return all(r["passes"] for r in ms)


def summarize(ms):
    return dict(
        max_fa=max(r["fa"] for r in ms),
        min_power=min(r["power"] for r in ms),
        max_loss=max(r["loss"] for r in ms),
        all_pass=joint(ms),
    )


def cases(path=ROOT / "crossyear/blocks.json"):
    return [Case(b) for b in load(path) if "counts" in b]
