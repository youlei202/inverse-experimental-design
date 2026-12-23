"""Portable readout/test tables, frontier certificates and independent replay."""

from .testing import ONE, ZERO, frac, test_table, apply_table, power, cell_count, distribution
from .model import check_mapping
from .search import labels, push


def bits(m):
    return (m - 1).bit_length()


def width(model, m):
    return {
        "bits_per_reading": bits(m),
        "payload_bps": float(frac(model.device["rate_hz"]) * bits(m))
        if "rate_hz" in model.device
        else None,
    }


def freeze(t, rule, which, budget, source, *, reference=None):
    p, q = push(t.p, rule), push(t.q, rule)
    h = test_table(p, q, t.n, t.fit_at.alpha)
    if t.sampling == "iid" and apply_table(q, h) - t.e1 < t.design:
        # A constant coin always has known power and size, even if calibration
        # uncertainty consumes the entire false alarm budget.
        h = test_table(p, p, t.n, t.design)
    mapping = (
        {"map": list(rule)}
        if isinstance(rule[0], int)
        else {"kernel": [list(map(str, row)) for row in rule]}
    )
    return {
        "id": which,
        "budget": budget,
        "plan": t.name,
        "n": t.n,
        "source": source,
        "sweep": reference is not None,
        **mapping,
        "test": h,
    }


def get_rule(recipe):
    if "map" in recipe:
        return tuple(recipe["map"])
    return tuple(tuple(map(frac, row)) for row in recipe["kernel"])


def check_recipes(model, recipes):
    """Prevent inconsistent budgets, permissions, sweeps or 'fixed' mappings."""
    spec = {t.name: t for t in model.plans}
    budgets = {f"{mode}_{i}": i for mode in ("fixed", "switch") for i in range(1, model.d + 1)}
    supplied = {"raw": tuple(range(model.d))}
    if "existing" in model.device:
        supplied["existing"] = tuple(model.device["existing"])
    for i, ids in enumerate(model.device.get("candidates", []), 1):
        supplied[f"candidate_{i}"] = tuple(ids)
    budgets.update({name: labels(ids) for name, ids in supplied.items()})
    active = min(model.device["labels"], model.d)
    vary = {"existing", "raw", f"fixed_{active}", f"switch_{active}"}
    expected = {(key, t.name, t.n) for key in budgets for t in spec.values()}
    expected.update(
        (key, t.name, t.n)
        for key in budgets
        if key in vary
        for group in model.lengths.values()
        for t in group
    )
    used = {}
    for r in recipes:
        key, name, n = r["id"], r["plan"], r["n"]
        record = (key, name, n)
        if record not in expected:
            raise ValueError(f"Unexpected or duplicate recipe {record}")
        expected.remove(record)
        m = budgets[key]
        if r["budget"] != m or r["test"]["n"] != n or r["sweep"] is not (n != spec[name].n):
            raise ValueError("Invalid budget or trial count")
        if ("map" in r) == ("kernel" in r):
            raise ValueError("Expected exactly one of map and kernel")
        kind = model.device["readout"]
        if "map" in r:
            check_mapping(r["map"], model.d, kind, m)
            rule = tuple(r["map"])
        else:
            if kind != "randomized" or len(r["kernel"]) != model.d:
                raise ValueError("Unpermitted or incomplete randomization")
            rule = tuple(distribution(row) for row in r["kernel"])
            if len(rule[0]) > m or any(len(row) != len(rule[0]) for row in rule):
                raise ValueError("Invalid kernel size")
        if labels(rule) != r["test"]["labels"] or (key in supplied and rule != supplied[key]):
            raise ValueError("Readout inconsistent with the specification")
        token = (key, name if key.startswith("switch_") else None)
        if used.setdefault(token, rule) != rule:
            raise ValueError("The fixed readout changed across plans or a trial sweep")
    if expected:
        raise ValueError("Incomplete recipes")


def frozen_recipes(s):
    model = s.model
    out = []
    capacity = min(model.device["labels"], model.d)
    for m in range(1, model.d + 1):
        for mode, candidates, _ in s.configurations(m):
            for t, c in zip(model.plans, candidates):
                out.append(freeze(t, c.rule, f"{mode}_{m}", m, c.origin))
    for t in model.plans:
        out.append(freeze(t, tuple(range(model.d)), "raw", model.d, "identity"))
        if "existing" in model.device:
            r = tuple(model.device["existing"])
            out.append(freeze(t, r, "existing", labels(r), "existing"))
        for j, r in enumerate(model.device.get("candidates", [])):
            out.append(freeze(t, tuple(r), f"candidate_{j + 1}", max(r) + 1, "supplied"))
    variants = []
    for recipe in out:
        if recipe["id"] in {"existing", "raw", f"fixed_{capacity}", f"switch_{capacity}"}:
            for t in model.lengths[recipe["plan"]]:
                variants.append(
                    freeze(
                        t,
                        get_rule(recipe),
                        recipe["id"],
                        recipe["budget"],
                        recipe["source"],
                        reference=True,
                    )
                )
    return out + variants


def classify(size_lo, size_hi, beta_lo, beta_hi, loss_lo, loss_hi, t):
    if size_hi <= t.alpha and beta_lo >= t.floor and loss_hi <= t.eps:
        return "pass"
    if size_lo > t.alpha or beta_hi < t.floor or loss_lo > t.eps:
        return "fail"
    return "unresolved"


def score(t, recipe, original):
    rule, table = get_rule(recipe), recipe["test"]
    p, q = push(t.p, rule), push(t.q, rule)
    size, beta = apply_table(p, table), apply_table(q, table)
    constant = len(set(r["prob"] for r in table["reject"])) <= 1 and (
        len(table["reject"]) in (0, cell_count(table["labels"], t.n))
    )
    e0, e1 = (ZERO, ZERO) if constant else (t.e0, t.e1)
    slo, shi = max(ZERO, size - e0), min(ONE, size + e0)
    blo, bhi = max(ZERO, beta - e1), min(ONE, beta + e1)
    # A test failing size can have a negative apparent loss. Keep its sign,
    # and never accept it on power alone.
    loss = t.full - beta
    llo, lhi = t.full_low - bhi, t.full_high - blo
    oracle = power(p, q, t.n, t.alpha)
    return {
        "id": recipe["id"],
        "budget": recipe["budget"],
        "plan": t.name,
        "n": t.n,
        "sweep": recipe["sweep"],
        "source": recipe["source"],
        "labels": labels(rule),
        "bits": bits(labels(rule)),
        "alpha": float(t.alpha),
        "epsilon": float(t.eps),
        "min_power": float(t.floor),
        "full": float(t.full),
        "full_low": float(t.full_low),
        "full_high": float(t.full_high),
        "size": float(size),
        "size_low": float(slo),
        "size_high": float(shi),
        "power": float(beta),
        "power_low": float(blo),
        "power_high": float(bhi),
        "loss": float(loss),
        "loss_low": float(llo),
        "loss_high": float(lhi),
        "reoptimized_power_at_alpha": float(oracle),
        "empirical": classify(size, size, beta, beta, loss, loss, t),
        "iid": classify(slo, shi, blo, bhi, llo, lhi, t),
        "original_power_target": float(original.need),
        "matches_original_power_empirical": size <= t.alpha and beta >= original.need,
        "matches_original_power_iid": shi <= t.alpha
        and blo >= max(original.floor, original.full_high - original.eps),
        "size_exact": str(size),
        "power_exact": str(beta),
    }


def all_scores(model, recipes):
    """No fit operation is used for the predictions from a frozen readout."""
    original = {t.name: t for t in model.plans}
    by_plan = {(t.name, t.n): t for t in model.plans}
    for l in model.lengths.values():
        by_plan.update({(t.name, t.n): t for t in l})
    return [score(by_plan[row["plan"], row["n"]], row, original[row["plan"]]) for row in recipes]


def joint(rows, status):
    results = {r[status] for r in rows}
    return "fail" if "fail" in results else "pass" if results == {"pass"} else "unresolved"


def summarize(model, scores):
    rows = []
    for name in dict.fromkeys(r["id"] for r in scores if not r["sweep"]):
        group = [r for r in scores if not r["sweep"] and r["id"] == name]
        m = max(r["labels"] for r in group)
        rows.append(
            {
                "id": name,
                "labels": m,
                **width(model, m),
                "worst_loss": max(r["loss"] for r in group),
                "worst_loss_low": max(r["loss_low"] for r in group),
                "worst_loss_high": max(r["loss_high"] for r in group),
                "max_size": max(r["size"] for r in group),
                "empirical": joint(group, "empirical"),
                "iid": joint(group, "iid"),
            }
        )
    return rows


def decision(s, scores, summary):
    model = s.model
    empirical = model.sampling == "empirical"
    summaries = {r["id"]: r for r in summary}
    frontier = []
    # A lower bound on max(target-power) implies a lower bound on
    # max(full-power), even for unequal tolerances and absolute floors.
    shift = min(min(t.eps, (t.full if empirical else t.full_low) - t.floor) for t in model.plans)
    for m in range(1, model.d + 1):
        for mode, cs, (bound, source) in s.configurations(m):
            key = f"{mode}_{m}"
            row = summaries[key]
            passes = row[model.sampling] == "pass"
            upper = max(c.gap for c in cs)
            if bound > upper or (passes and bound > 0):
                raise ArithmeticError(f"Inconsistent feasibility bounds for {key}")
            verdict = "verified" if passes else "impossible" if bound > 0 else "unresolved"
            frontier.append(
                {
                    "id": key,
                    "budget": m,
                    "mode": mode,
                    "verdict": verdict,
                    "active_labels": row["labels"],
                    "bits": row["bits_per_reading"],
                    "gap_lower": float(bound),
                    "gap_upper": float(upper),
                    "gap_lower_exact": str(bound),
                    "gap_upper_exact": str(upper),
                    "proof": source,
                    "unavoidable_loss_lower": float(max(ZERO, bound + shift)),
                    "frozen_worst_loss": row["worst_loss"],
                    "tested_at_m": s.checked[m],
                    "deterministic_exhaustive": s.exhausted[m],
                }
            )
    ranges = {}
    cap = min(model.device["labels"], model.d)
    for mode in ("fixed", "switch"):
        group = [v for v in frontier if v["mode"] == mode]
        lower = next((v["budget"] for v in group if v["verdict"] != "impossible"), None)
        upper = next((v["budget"] for v in group if v["verdict"] == "verified"), None)
        state = (
            "infeasible_even_full" if lower is None else "minimum" if lower == upper else "interval"
        )
        ranges[mode] = {
            "low": lower,
            "high": upper,
            "claim": state,
            "at_capacity": group[cap - 1]["verdict"],
            "one_fewer": group[upper - 2] if upper and upper > 1 else None,
        }
    allowed = model.device["mode"]
    fixed = ranges["fixed"]
    actual = ranges[allowed]
    existing = summaries.get("existing", {}).get(model.sampling)
    if existing == "pass":
        action, selected = "keep_existing", "existing"
    elif (
        allowed == "switch"
        and actual["at_capacity"] == "verified"
        and (fixed["high"] is None or actual["high"] < fixed["high"])
    ):
        action, selected = "switch_before_run", f"switch_{actual['high']}"
    elif fixed["at_capacity"] == "verified":
        action, selected = "keep_capacity", f"fixed_{fixed['high']}"
    elif actual["claim"] == "infeasible_even_full":
        action, selected = "change_sample_or_sensor", None
    elif actual["at_capacity"] == "impossible" and actual["high"] is not None:
        action = "upgrade_exact" if actual["high"] == actual["low"] else "upgrade_feasible"
        selected = f"{allowed}_{actual['high']}"
    else:
        action = "unresolved"
        selected = f"{allowed}_{actual['high']}" if actual["high"] else None
    return {
        "frontier": frontier,
        "minimum": ranges,
        "recommendation": {
            "action": action,
            "selected": selected,
            "mode": allowed,
            "capacity": model.device["labels"],
            "basis": model.sampling,
            "existing": existing,
            "alternative_if_known_before_run": ranges["switch"]["at_capacity"],
        },
    }


def model_summary(model):
    return {
        "states": model.states,
        "class_counts": model.N,
        "one_draw_TV": {k: float(r) for k, r in model.radii.items()},
        "confidence": float(model.confidence),
        "sampling": model.sampling,
        "device": model.device,
        "plans": [
            {
                "name": t.name,
                "n": t.n,
                "nominal_alpha": float(t.design),
                "fit_alpha": float(t.fit_at.alpha),
                "alpha": float(t.alpha),
                "e0": float(t.e0),
                "e1": float(t.e1),
                "full": float(t.full),
                "full_low": float(t.full_low),
                "full_high": float(t.full_high),
                "epsilon": float(t.eps),
                "min_power": float(t.floor),
            }
            for t in model.plans
        ],
    }


def mappings(states, recipes):
    rows = []
    for recipe in recipes:
        if recipe["sweep"]:
            continue
        rule = get_rule(recipe)
        for state, row in zip(states, rule):
            entries = [(row, ONE)] if isinstance(row, int) else enumerate(row)
            for label, mass in entries:
                if mass:
                    rows.append(
                        {
                            "id": recipe["id"],
                            "plan": recipe["plan"],
                            "x": state,
                            "label": label,
                            "probability": str(mass),
                        }
                    )
    return rows
