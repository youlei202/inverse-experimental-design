"""Finite search for feasible instruments, kept separate from impossibility proofs."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import comb
from .testing import F, ONE, ZERO, cells, fit, cell_count
from .readouts import project
from .bounds import context_bounds, pair_bound, roc_bound


def labels(rule):
    return max(rule) + 1 if isinstance(rule[0], int) else len(rule[0])


def push(p, rule):
    if not isinstance(rule[0], int):
        return project(p, rule)
    q = [ZERO] * labels(rule)
    for z, mass in zip(rule, p):
        q[z] += mass
    return tuple(q)


def canonical(values):
    names = {}
    return tuple(names.setdefault(x, len(names)) for x in values)


def is_contiguous(rule):
    return sum(a != b for a, b in zip(rule, rule[1:])) == labels(rule) - 1


def refine(bits):
    """Couple private threshold coins via a shared uniform for the current draw."""
    d = len(bits[0])
    patterns = {}
    rows = []
    for i in range(d):
        vr = [b[i] for b in bits]
        cuts = sorted({ZERO, ONE, *vr})
        row = {}
        for a, b in zip(cuts, cuts[1:]):
            pattern = tuple(t >= b for t in vr)
            key = patterns.setdefault(pattern, len(patterns))
            if len(patterns) > d:
                return None  # Identity already costs fewer labels.
            row[key] = row.get(key, ZERO) + b - a
        rows.append(row)
    if all(len(row) == 1 for row in rows):
        return tuple(next(iter(row)) for row in rows)
    return tuple(tuple(row.get(z, ZERO) for z in range(len(patterns))) for row in rows)


def partitions(d, m, contiguous):
    """Canonical restricted growth sequences or interval partitions."""
    if contiguous:
        for cut in combinations(range(1, d), m - 1):
            boundaries = (0,) + cut + (d,)
            yield tuple(
                i for i, (a, b) in enumerate(zip(boundaries, boundaries[1:])) for _ in range(b - a)
            )
    else:

        def grow(prefix, used):
            if len(prefix) == d:
                yield prefix
                return
            choices = range(min(m, used + 1))
            if d - len(prefix) == m - used:
                choices = (used,)
            for z in choices:
                yield from grow(prefix + (z,), max(used, z + 1))

        yield from grow((0,), 1)


@lru_cache(maxsize=20000)
def stirling(d, m):
    if d == m or m == 1:
        return 1
    return stirling(d - 1, m - 1) + m * stirling(d - 1, m)


@dataclass(frozen=True)
class Candidate:
    gap: F
    rule: tuple
    origin: str


def best(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return min((a, b), key=lambda x: (x.gap, labels(x.rule)))


def proof_lower(model, which):
    p = [model.plans[i].optimistic for i in which]
    d = model.d
    base = max(v.target - fit(cells(v.p, v.q, v.n), v.alpha)[0] for v in p)
    lower = [None] + [(base, "full_information")] * d
    lower[1] = max((max(v.target - v.alpha for v in p), "constant"), lower[1])
    if d >= 2:
        pair = pair_bound(p)
        if pair is not None:
            lower[2] = max(lower[2], (pair, "same_or_opposite"))
        binary = roc_bound(p, model.tolerance, model.nodes)
        if binary:
            lower[2] = max(lower[2], (binary[0], f"binary_ROC({binary[3]} splits)"))
    context = context_bounds(p, model)
    if context:
        for m, (bound, t) in enumerate(context, start=1):
            lower[m] = max(lower[m], (bound, f"context_DP({t})"))
    return lower


def scenario_loss(plan, p, q):
    pt = plan.fit_at
    opt = plan.optimistic
    table = cells(p, q, pt.n)
    beta = fit(table, pt.alpha)[0]
    conservative = pt.target - beta
    if plan.sampling == "iid":
        conservative = min(conservative, plan.conservative_target() - plan.design)
    optimistic = opt.target - (beta if pt.alpha == opt.alpha else fit(table, opt.alpha)[0])
    return conservative, optimistic


class Search:
    """Compare equal per-event label budgets with and without pre-run selection."""

    def __init__(self, model):
        self.model = model
        d = model.d
        self.d, self.K = d, len(model.plans)
        self.family = model.device["readout"]
        self.indiv = [[None] * (d + 1) for _ in model.plans]
        self.shared = [None] * (d + 1)
        self.lower = [proof_lower(model, [i]) for i in range(self.K)]
        self.lower_shared = (
            self.lower[0].copy() if self.K == 1 else proof_lower(model, range(self.K))
        )
        self.checked = [0] * (d + 1)
        self.exhausted = [False] * (d + 1)
        self.exact_shared = [None] * (d + 1)
        self.exact_each = [[None] * (d + 1) for p in model.plans]
        self.seen = set()

    def consider(self, rule, origin):
        if rule is None or rule in self.seen:
            return
        if self.family != "randomized" and not isinstance(rule[0], int):
            return
        if self.family == "contiguous" and not is_contiguous(rule):
            return
        d = labels(rule)
        self.seen.add(rule)
        self.checked[d] += 1
        p = push(self.model.plans[0].p, rule)
        loss = [scenario_loss(t, p, push(t.q, rule)) for t in self.model.plans]
        candidate = Candidate(max(u for u, _ in loss), rule, origin)
        self.shared[d] = best(self.shared[d], candidate)
        for i, (u, _) in enumerate(loss):
            self.indiv[i][d] = best(self.indiv[i][d], Candidate(u, rule, origin))
        if isinstance(rule[0], int):
            gap = max(v for _, v in loss)
            if self.exact_shared[d] is None or gap < self.exact_shared[d]:
                self.exact_shared[d] = gap
            for i, (_, gap) in enumerate(loss):
                if self.exact_each[i][d] is None or gap < self.exact_each[i][d]:
                    self.exact_each[i][d] = gap

    def threshold_candidates(self):
        points = [p.fit_at for p in self.model.plans]
        rocs = [roc_bound([p], self.model.tolerance, self.model.nodes) for p in points]
        common = roc_bound(points, self.model.tolerance, self.model.nodes)
        bits = [r[2] for r in rocs]
        for b in bits + ([common[2]] if common else []):
            self.consider(refine([b]), "binary_ROC")
            for t in (ZERO, F(1, 2), ONE):
                self.consider(canonical((v >= t if t else v > t) for v in b), "binary_threshold")
        self.consider(refine(bits), "coupled_cuts")
        for t in (ZERO, F(1, 2), ONE):
            self.consider(
                canonical(tuple(v >= t if t else v > t for v in row) for row in zip(*bits)),
                "joint_cut",
            )
        # Baselines for the physical state order, plus a hierarchy of refinements
        # along each likelihood ratio. The full empirical power is re-evaluated.
        for m in range(2, self.d):
            self.consider(tuple(i * m // self.d for i in range(self.d)), "equal_width")
        for pt in points:
            order = sorted(range(self.d), key=lambda i: pt.q[i] / pt.p[i])
            if self.d > 16:
                ranks = {i: k for k, i in enumerate(order)}
                for m in (3, 4, 8, 16):
                    self.consider(
                        tuple(ranks[i] * m // self.d for i in range(self.d)), "likelihood_bins"
                    )

    def exhaustive(self):
        interval = self.family == "contiguous"
        left = self.model.partition_cap
        # Bound exact NP work, even if the partition count alone is small.
        work = 800000
        for m in range(2, self.d):
            num = comb(self.d - 1, m - 1) if interval else stirling(self.d, m)
            estimate = num * sum(cell_count(m, t.n) for t in self.model.plans)
            if num > left or estimate > work:
                continue
            for rule in partitions(self.d, m, interval):
                self.consider(rule, "enumeration")
            left -= num
            work -= estimate
            self.exhausted[m] = True

    def merge_path(self):
        # Greedily merge the least damaging pair. This contributes upper
        # bounds only. Exhaustive search supersedes this pass for small tables.
        if self.d > 18 or all(self.exhausted[1:]):
            return
        work = 300000
        rule = tuple(range(self.d))
        for m in range(self.d - 1, 1, -1):
            if self.exhausted[m]:
                rule = self.shared[m].rule
                if not isinstance(rule[0], int):
                    break
                continue
            cost = comb(m + 1, 2) * sum(cell_count(m, t.n) for t in self.model.plans)
            if cost > work:
                break
            work -= cost
            for a, b in combinations(range(m + 1), 2):
                new = canonical(a if z == b else z for z in rule)
                self.consider(new, "merge")
            rule = self.shared[m].rule
            if not isinstance(rule[0], int):
                break

    def run(self):
        d = self.d
        self.consider((0,) * d, "constant")
        self.consider(tuple(range(d)), "full")
        self.exhausted[1] = self.exhausted[d] = True
        device = self.model.device
        if "existing" in device:
            self.consider(tuple(device["existing"]), "existing")
        for row in device.get("candidates", []):
            self.consider(tuple(row), "supplied")
        if d > 1:
            self.threshold_candidates()
            self.exhaustive()
            self.merge_path()
        for m in range(1, d + 1):
            self.shared[m] = best(self.shared[m], self.shared[m - 1])
            for i in range(self.K):
                self.indiv[i][m] = best(self.indiv[i][m], self.indiv[i][m - 1])
            if self.exhausted[m] and self.family != "randomized":
                self.lower_shared[m] = max(
                    self.lower_shared[m], (self.exact_shared[m], "enumeration")
                )
                for i in range(self.K):
                    self.lower[i][m] = max(self.lower[i][m], (self.exact_each[i][m], "enumeration"))
        # More labels cannot raise the optimal deficit. Dedicated impossibility
        # applies also to the shared instrument.
        for m in range(d, 0, -1):
            for i in range(self.K):
                if m < d and self.lower[i][m + 1][0] > self.lower[i][m][0]:
                    value, why = self.lower[i][m + 1]
                    self.lower[i][m] = (value, f"at_least_{m + 1}/{why}")
                bound, why = self.lower[i][m]
                self.lower_shared[m] = max(
                    self.lower_shared[m], (bound, f"{self.model.plans[i].name}/{why}")
                )
            if m < d and self.lower_shared[m + 1][0] > self.lower_shared[m][0]:
                value, why = self.lower_shared[m + 1]
                self.lower_shared[m] = (value, f"at_least_{m + 1}/{why}")
        return self

    def configurations(self, m):
        common = self.shared[m]
        dedicated = [r[m] for r in self.indiv]
        yield "fixed", [common] * self.K, self.lower_shared[m]
        yield "switch", dedicated, max(r[m] for r in self.lower)
