"""Problem definition and simultaneous finite-sample error budgets."""

import csv
from collections import Counter
from dataclasses import dataclass
from math import isqrt
from .testing import F, ONE, ZERO, MAX_STATES, cells, fit, frac, counts


def keys(obj, allowed, where):
    bad = obj.keys() - set(allowed.split())
    if bad:
        raise ValueError(f"{where} contains unknown fields: {sorted(bad)}")


def integer(x, name, minimum=1):
    if not isinstance(x, int) or isinstance(x, bool) or x < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return x


def probability(value, name, *, strict=False):
    x = frac(value)
    if not 0 <= x <= 1 or (strict and x in (0, 1)):
        raise ValueError(f"Invalid {name}: {value}")
    return x


def mixture(value):
    if isinstance(value, str):
        value = {value: 1}
    if not isinstance(value, dict) or not all(isinstance(k, str) and k for k in value):
        raise ValueError("A mixture requires a class name or class-to-weight mapping")
    weights = {k: probability(v, "mixture weight") for k, v in value.items()}
    if sum(weights.values()) != ONE:
        raise ValueError("Class mixture weights must sum to 1 exactly. Use fractions or decimals.")
    return {k: v for k, v in weights.items() if v}


def read_counts(path, states, classes):
    data = {k: Counter() for k in classes}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        if not rows.fieldnames or set(rows.fieldnames) not in (
            {"class", "x"},
            {"class", "x", "count"},
        ):
            raise ValueError("Expected CSV columns class,x and optionally count")
        if len(set(rows.fieldnames)) != len(rows.fieldnames):
            raise ValueError("Repeated CSV column")
        for i, row in enumerate(rows, start=2):
            if None in row or None in row.values():
                raise ValueError(f"CSV row {i}: expected exactly {len(rows.fieldnames)} fields")
            c, x = row["class"], row["x"]
            if c not in data or x not in states:
                raise ValueError(f"CSV row {i}: class={c!r} or observation={x!r} not in plan")
            amount = int(row.get("count", "1"))
            data[c][x] += integer(amount, "count", 0)
    if any(not sum(row.values()) for row in data.values()):
        raise ValueError("Require one or more observations per class")
    return {k: tuple(row[x] for x in states) for k, row in data.items()}


def radius(d, N, L, confidence):
    """Simultaneous TV radius, rounded up to 10^-12 by integer arithmetic."""
    if d == 1:
        return ZERO
    # Number of subsets per class <= 2^d. A one-sided bound suffices:
    # complementary subsets handle the opposite direction.
    ratio = L / (ONE - confidence)
    shift = (int(-(-ratio // 1)) - 1).bit_length()
    # ln 2 < 693148/10^6. Integer ceil(sqrt(a/b)) isomorphism for positive a.
    scale = 10**12
    a = 693148 * (d + shift) * scale**2
    b = 2 * 10**6 * N
    return min(ONE, F(isqrt((a - 1) // b) + 1, scale))


@dataclass(frozen=True)
class Point:
    """At this size, require at least this empirical power."""

    p: tuple
    q: tuple
    n: int
    alpha: F
    target: F


@dataclass(frozen=True)
class Plan:
    name: str
    n: int
    alpha: F
    design: F
    eps: F
    floor: F
    p: tuple
    q: tuple
    e0: F
    e1: F
    full: F
    full_low: F
    full_high: F
    sampling: str

    @property
    def need(self):
        return max(self.floor, self.full - self.eps)

    @property
    def fit_at(self):
        if self.sampling == "empirical":
            return Point(self.p, self.q, self.n, self.design, self.need)
        return Point(
            self.p,
            self.q,
            self.n,
            min(self.design, max(ZERO, self.alpha - self.e0)),
            max(self.floor, self.full_high - self.eps) + self.e1,
        )

    @property
    def optimistic(self):
        if self.sampling == "empirical":
            return Point(self.p, self.q, self.n, self.alpha, self.need)
        return Point(
            self.p,
            self.q,
            self.n,
            min(ONE, self.alpha + self.e0),
            max(self.floor, self.full_low - self.eps) - self.e1,
        )

    def conservative_target(self):
        if self.sampling == "empirical":
            return self.need
        return max(self.floor, self.full_high - self.eps)


def check_device(device, d):
    keys(device, "labels mode readout existing rate_hz candidates", "device")
    integer(device["labels"], "device.labels")
    if device["mode"] not in ("fixed", "switch"):
        raise ValueError("device.mode must be fixed or switch")
    if device["readout"] not in ("randomized", "deterministic", "contiguous"):
        raise ValueError("device.readout must be randomized, deterministic or contiguous")
    if "rate_hz" in device and frac(device["rate_hz"]) <= 0:
        raise ValueError("rate_hz must be positive")
    if "existing" in device:
        check_mapping(device["existing"], d, device["readout"], device["labels"])
    if not isinstance(device.get("candidates", []), list):
        raise ValueError("device.candidates must be a list of deterministic mappings")
    for a in device.get("candidates", []):
        check_mapping(a, d, device["readout"], d)


def check_mapping(a, d, readout, capacity):
    if not isinstance(a, list) or len(a) != d:
        raise ValueError("Supply a list of zero-based labels in states order")
    for x in a:
        integer(x, "existing label", 0)
    if max(a) >= capacity or max(a) + 1 != len(set(a)):
        raise ValueError("Existing labels must be dense, zero-based and within capacity")
    if readout == "contiguous" and len(set(a)) != 1 + sum(i != j for i, j in zip(a, a[1:])):
        raise ValueError("Existing mapping is not contiguous")


class Model:
    def __init__(self, spec, path, *, validation=False):
        keys(spec, "states null plans device confidence sampling search", "plan")
        self.raw = spec
        if not isinstance(spec["states"], list):
            raise ValueError("states must be an ordered list")
        self.states = tuple(map(str, spec["states"]))
        self.d = d = len(self.states)
        if d < 1 or d > MAX_STATES or len(set(self.states)) != d or "" in self.states:
            raise ValueError(f"Provide 1 to {MAX_STATES} distinct nonempty state names")
        self.device = spec["device"]
        check_device(self.device, d)
        self.sampling = spec.get("sampling", "iid")
        if self.sampling not in ("iid", "empirical"):
            raise ValueError("sampling must be iid or empirical")
        self.confidence = probability(spec.get("confidence", 0.95), "confidence", strict=True)
        self.search = spec.get("search", {})
        keys(self.search, "partitions nodes tolerance exact_context max_context_work", "search")
        self.partition_cap = integer(self.search.get("partitions", 5000), "partitions", 0)
        self.nodes = integer(self.search.get("nodes", 600), "nodes", 0)
        self.tolerance = probability(
            self.search.get("tolerance", "1/10000000"), "tolerance", strict=True
        )
        self.context_dim = integer(self.search.get("exact_context", 10), "exact_context", 0)
        if self.context_dim > 12:
            raise ValueError("At most 12 states for exact subset bounds")
        self.context_work = integer(self.search.get("max_context_work", 150000), "work", 0)
        if not isinstance(spec["plans"], list) or not spec["plans"]:
            raise ValueError("Provide at least one plan")
        null = mixture(spec["null"])
        alternatives = [mixture(t["alt"]) for t in spec["plans"]]
        classes = sorted(set(null).union(*(q.keys() for q in alternatives)))
        self.freq = read_counts(path, self.states, classes)
        self.N = {k: sum(row) for k, row in self.freq.items()}
        self.radii = {k: radius(d, n, len(classes), self.confidence) for k, n in self.N.items()}

        def mix(law):
            probs = tuple(
                sum(w * F(self.freq[k][i], self.N[k]) for k, w in law.items()) for i in range(d)
            )
            err = sum(w * self.radii[k] for k, w in law.items())
            return probs, err

        p, radius0 = mix(null)
        if not validation and min(p) <= 0:
            raise ValueError(
                "Zero calibration background mass. Redefine bins before calibration "
                "or obtain more data. No automatic pseudocounts."
            )
        self.plans = []
        self.lengths = {}
        for spec_j, alt in zip(spec["plans"], alternatives):
            keys(spec_j, "name alt n alpha epsilon design_alpha min_power lengths", "plan item")
            q, radius1 = mix(alt)
            name = spec_j["name"]
            if not isinstance(name, str) or not name or name in self.lengths:
                raise ValueError("Plan names must be distinct nonempty strings")
            n = integer(spec_j["n"], "n")
            alpha = probability(spec_j["alpha"], "alpha", strict=True)
            da = probability(spec_j.get("design_alpha", alpha), "design_alpha", strict=True)
            if da > alpha:
                raise ValueError("design_alpha must not exceed alpha")
            eps = probability(spec_j["epsilon"], "epsilon")
            floor = probability(spec_j.get("min_power", 0), "min_power")
            lengths = spec_j.get("lengths", [])
            if not isinstance(lengths, list):
                raise ValueError("lengths must be an array")

            def make(m):
                counts(d, m)
                # n*TV is safe for IID laws, including a common calibration
                # split reused in all plans. It does not assume independent plans.
                e0, e1 = min(ONE, m * radius0), min(ONE, m * radius1)
                raw = cells(p, q, m)
                full = fit(raw, alpha)[0]
                # With a null-free cell in validation, even an empirical
                # size-zero test need not be feasible if e0 exceeds alpha.
                low = alpha if e0 > alpha else max(alpha, fit(raw, alpha - e0)[0] - e1)
                high = min(ONE, fit(raw, min(ONE, alpha + e0))[0] + e1)
                return Plan(
                    name, m, alpha, da, eps, floor, p, q, e0, e1, full, low, high, self.sampling
                )

            self.plans.append(make(n))
            self.lengths[name] = [
                make(k) for k in sorted(set(integer(k, "lengths entry") for k in lengths) - {n})
            ]
