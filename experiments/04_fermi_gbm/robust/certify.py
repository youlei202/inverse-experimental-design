"""Finite robustness certificates. Python standard library, exact rational decisions.

The constants are witnesses. No feasibility or infeasibility claim relies on an
optimizer status. Generated decimals are for display only.
"""

import argparse
import csv
import hashlib
import json
from fractions import Fraction as F
from io import StringIO
from itertools import combinations

from evaluate import (
    ALPHA,
    RESULTS,
    ENERGIES,
    EPS,
    FLOOR,
    OLD,
    OLD_TESTS,
    ROOT,
    SIGNALS,
    cases,
    distribution,
    dot,
    joint,
    load,
    mix,
    np_rule,
    require,
    summarize,
)
from policy import CODES, GUARD, mass4

T = "2025-01-18"
B = "2026-01-20"
V = "2026-01-21"
M = "2025-01-25"
D = "2025-01-10"
J = "2025-01-01"
FROZEN_MATCH = [(T, J), (M, D), ("2025-01-02", B), ("2026-01-19", V)]
TRIANGLES = [(T, J, V), (M, B, "2026-01-22")]
CHECKSUMS = {
    "crossyear/blocks.json": "4e1053fc6cd8328442d755f0b21cbd18c9388f9aae9a758bf6b65b2c61501015",
    "fermi/frozen.json": "1cf16296ea6e94d88c9ca7b063b74e1208aa869dcdadd18ad839b953760fa815",
    "fermi/calibration.json": "8d6dccddb73f6b052e6c289a9977859cd4215d3fcb5c8565ee111d988c8e8dd6",
    "crossyear/report.json": "a4cc999ff1259fdf807ee911d50aa825e090d2ebf7918baf184d431fcec1197f",
    "robust/february/seal.json": "7ddeffaf1fdbe7f109f3ed19d0998f08f20fdafc81c288753e07dc5c0f2e0ddc",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_text(x, exact=False):
    return (
        json.dumps(
            x,
            default=str if exact else float,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )


def csv_text(rows):
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow(
            {k: format(float(v), ".12g") if isinstance(v, F) else v for k, v in r.items()}
        )
    return out.getvalue()


def compact(h):
    return " ".join(f"{i}@{p}" for i, p in enumerate(h) if p)


def check_lower_bounds(data):
    # This two-day certificate works even with up to 499 unlabeled background
    # references drawn without replacement, in the model in the report.
    t, b = data[T], data[B]
    slack_t = ALPHA + F(499, t.n)
    slack_b = ALPHA + F(499, b.n)
    k = (F("10.98"), F("13.77"))
    require(all(b.gamma[j] >= k[j] * slack_b for j in (0, 1)), "label ratios")
    z = [[s - ki * p for s, p in zip(signal, b.p)] for ki, signal in zip(k, SIGNALS)]
    sep = max(x + y / 2 for x, y in zip(*z))
    require(sep < 0, "two distinct labels needed")

    def cover(c, u, v):
        # If z_1.a>=0, z_2.b>=0 and a+b<=1, then c.(a+b)
        # cannot exceed the sum of the coordinate-wise nonnegative maxima.
        return tuple(max(F(0), cx + u * zx, cx + v * zy) for cx, zx, zy in zip(c, *z))

    pmass = cover(t.p, F("0.4"), F("0.32"))
    remaining = 1 - sum(pmass)
    r = F("0.058")
    require(remaining > F("0.865") and r * remaining > slack_t, "residual label rate")
    weight = F("0.6")
    combined = [x + weight * y for x, y in zip(*SIGNALS)]
    signal = cover(combined, F("1.03"), F("0.345"))
    needed = (t.gamma[0] + weight * t.gamma[1] - (1 + weight) * r) / (1 - r)
    require(needed > sum(signal), "three-label exclusion")
    rows = [
        {
            "channel": i,
            "p_A": t.p[i],
            "p_B": b.p[i],
            "s50": SIGNALS[0][i],
            "s100": SIGNALS[1][i],
            "z50": z[0][i],
            "z100": z[1][i],
            "p_cap": pmass[i],
            "s_cap": signal[i],
        }
        for i in range(128)
    ]
    item = {
        "reference_limit": 499,
        "days": [T, B],
        "a_A": slack_t,
        "a_B": slack_b,
        "gamma_A": t.gamma,
        "gamma_B": b.gamma,
        "ratios": k,
        "separation_max": sep,
        "remaining_min": remaining,
        "residual_rejection_bound": r,
        "upper": sum(signal),
        "required": needed,
        "contradiction": needed - sum(signal),
    }

    # Additional question: if the energy is known BEFORE recording but
    # the date-specific background is learned only afterward, is one bit enough?
    single = []
    for j, key, threshold, price in [(0, B, 11, F("1.43")), (1, V, F("12.949"), F("0.19"))]:
        y = data[key]
        require(y.gamma[j] >= threshold * ALPHA, "single ratio")
        residual = 1 - max(pa / pb for pa, pb in zip(t.p, y.p)) / threshold
        require(residual > ALPHA / t.gamma[j], "reverse orientation")
        coeff = (1 - t.gamma[j]) / (1 - ALPHA)
        ub = sum(
            max(0, s - coeff * pt + price * (s - threshold * pu))
            for s, pt, pu in zip(SIGNALS[j], t.p, y.p)
        )
        require(ub < 1 - coeff, "task-specific bit excluded")
        single.append(
            {
                "energy": ENERGIES[j],
                "days": [T, key],
                "ratio": threshold,
                "price": price,
                "remaining_min": residual,
                "coefficient": coeff,
                "upper": ub,
                "required": 1 - coeff,
            }
        )
    return {"three_labels": item, "task_specific_bits": single}, rows


def vector(full, partial=()):
    h = [F(int(i in full)) for i in range(128)]
    for i, x in partial:
        h[i] = F(x)
    return tuple(h)


def lookup(first, second):
    table = [(1 - x - y, x, y) for x, y in zip(first, second, strict=True)]
    require(all(min(row) >= 0 and sum(row) == 1 for row in table), "invalid three-label rule")
    return table


def three_lut():
    # 70% of channel 35 contributes to the first label and 30% to the second.
    return lookup(
        vector(range(31, 35), [(35, "0.7")]), vector(range(47, 54), [(30, "0.15"), (35, "0.30")])
    )


def profiles():
    return {
        "fixed52": (vector(range(31, 35), [(35, "0.75")]), vector(range(46, 53))),
        "I": (vector(range(30, 36), [(36, "0.5")]), vector(range(45, 54), [(42, "0.6")])),
        "II": (vector(range(31, 35), [(35, "0.9")]), vector(range(46, 53))),
        "III": (vector(range(32, 35), [(31, "0.80")]), vector(range(47, 53), [(46, "0.3")])),
    }


def profile_for(day):
    return "I" if day in (T, M) else "III" if day in (D, B, V) else "II"


def frozen_limits(data):
    # Even a full-alphabet randomized test has to obey both dates.
    def conflict(t, u, j=0):
        val, h, lam = np_rule(data[u].p, data[t].q[j])
        return {
            "target_day": t,
            "null_day": u,
            "keV": ENERGIES[j],
            "upper": val,
            "target": data[t].target[j],
            "difference": data[t].target[j] - val,
            "slope": lam,
            "attaining": compact(h),
        }

    matching = [conflict(a, b) for a, b in FROZEN_MATCH]
    require(len({x for pair in FROZEN_MATCH for x in pair}) == 8, "not a matching")
    triangles = []
    for g in TRIANGLES:
        for a, b in combinations(g, 2):
            triangles.append(max([conflict(a, b), conflict(b, a)], key=lambda r: r["difference"]))
    require(
        len({x for tri in TRIANGLES for x in tri}) == 6
        and min(z["difference"] for z in triangles + matching) > 0,
        "incompatible pairs",
    )

    # Sharp worst-loss optima, with both tasks realized by a single mapping.
    risk = []
    pair = []
    for i, u in enumerate([B, V]):
        val, h, lam = np_rule(data[u].p, data[T].q[i])
        pair.append(h)
        metrics = [c.score(i, h) for c in data.values()]
        lb = data[T].beta[i] - val
        require(
            max(m["fa"] for m in metrics) <= ALPHA
            and min(m["power"] for m in metrics) >= FLOOR
            and max(m["loss"] for m in metrics) == lb
            and lb > EPS,
            "minimax certificate",
        )
        risk.append(
            {
                "energy": ENERGIES[i],
                "null_day": u,
                "target_day": T,
                "target": data[T].target[i],
                "full": data[T].beta[i],
                "power_cap": val,
                "slope": lam,
                "sharp_loss": lb,
                "rule": compact(h),
            }
        )
    lookup(*pair)
    pairs = profiles()
    for tests in pairs.values():
        lookup(*tests)
    table = {}
    for day, c in data.items():
        table[day] = {
            key: all(c.score(i, h)["passes"] for i, h in enumerate(g)) for key, g in pairs.items()
        }
        require(table[day][profile_for(day)], "wrong profile")
    cover = {
        key: sum(any(row[name] for name in names) for row in table.values())
        for key, names in [
            ("one", ["fixed52"]),
            ("two", ["II", "III"]),
            ("three", ["I", "II", "III"]),
        ]
    }
    require(cover == {"one": 52, "two": 54, "three": 56}, "sharp coverage")
    lut = {key: [compact(h) for h in hs] for key, hs in pairs.items()}
    return {
        "minimax": risk,
        "matching": matching,
        "triangles": triangles,
        "coverage": cover,
        "presets": lut,
        "applicable": table,
    }, pair


def calibration():
    p0 = tuple(
        sum(col) / 7
        for col in zip(
            *(distribution(b["counts"]) for b in load(ROOT / "fermi/calibration.json")["blocks"])
        )
    )
    ref = []
    for i, s in enumerate(SIGNALS):
        h = [dot(r, OLD_TESTS[i]) for r in OLD]
        q = mix(p0, s)
        ref.append((h, dot(h, p0), np_rule(p0, q)[0], dot(h, q)))
    return p0, ref


def drift(c, i, initial):
    p0, ref = initial
    h, a0, v0, b0 = ref[i]
    d = [x - y for x, y in zip(c.p, p0)]
    tv = sum(abs(x) for x in d) / 2
    da = dot(d, h)
    old = c.fixed_old(i)
    v, g, lam = c.opt[i]
    dv = v - v0
    L0 = v0 - b0
    shift = old["loss"] - L0
    require(da == old["fa"] - a0 and shift == dv - da / 2, "drift identity")
    old_best, _ = c.best_on(i, OLD)
    regret = sum((q - lam * p) * (a - b) for q, p, a, b in zip(c.q[i], c.p, g, h))
    idle = lam * (ALPHA - old["fa"])
    require(regret >= 0 and regret + idle == old["loss"], "dual regret")
    return {
        "day": c.day,
        "keV": ENERGIES[i],
        "tv": tv,
        "base_fa": a0,
        "base_loss": L0,
        "fa": old["fa"],
        "power": old["power"],
        "signed_loss": old["loss"],
        "fa_drift": da,
        "power_drift": da / 2,
        "oracle_drift": dv,
        "loss_drift": shift,
        "shadow_price": lam,
        "pricing_term": idle,
        "selection_term": regret,
        "best_loss_old_encoding": old_best["loss"],
        "passes": old["passes"],
        "diagnosis": ("keep" if old["passes"] else "retest" if old_best["passes"] else "recode"),
    }


def coverage_summary(table):
    # Group by date before applying the gate.
    per_day = {}
    for day, i, item in table:
        per_day.setdefault(day, []).append(item)
    bad = [k for k, v in per_day.items() if not joint(v)]
    return dict(
        **summarize([r for _, _, r in table]), passed_days=len(per_day) - len(bad), failed=bad
    )


def margin_check(data):
    # Worst independent proportional miscalibration of the observed masses.
    # All rejections monotonically increase with either effective budget.
    u = data[B]
    bstar = FLOOR * mass4(u.p)[1] / mass4(u.q[0])[1]
    tol = (ALPHA - bstar) / (ALPHA + bstar)
    guard = ALPHA * (1 - tol)
    points = {}
    for name, budget in [
        ("floor", bstar),
        ("three_percent_lower", GUARD / F("1.03")),
        ("as_designed", GUARD),
        ("upper", ALPHA),
    ]:
        scores = [c.four(i, budget)[0] for c in data.values() for i in [0, 1]]
        points[name] = dict(budget=budget, **summarize(scores))
        require(joint(scores), "guard infeasible")
    require(
        GUARD / F(".97") == ALPHA
        and u.four(0, bstar)[0]["power"] == FLOOR
        and mass4(u.p)[1] > ALPHA,
        "critical calibration",
    )
    return {"critical_budget": bstar, "max_relative": tol, "optimal_guard": guard, "values": points}


def run():
    for path, hexdigest in CHECKSUMS.items():
        require(
            sha((RESULTS if path == "crossyear/report.json" else ROOT) / path) == hexdigest,
            "changed input " + path,
        )
    data = {c.day: c for c in cases()}
    require(list(data) == [f"{y}-01-{d:02}" for y in [2025, 2026] for d in range(1, 29)], "dates")
    dual, rows = check_lower_bounds(data)
    limits, minimax = frozen_limits(data)
    bounds = margin_check(data)
    ref = load(RESULTS / "crossyear/report.json")
    calibration_data = calibration()
    dag, detail, decoders = [], [], []
    results = {}
    tri = three_lut()
    for c in data.values():
        require(
            c.binary_bound > EPS and all(x >= FLOOR for x in c.beta),
            "binary bound or power ceiling",
        )
        lookup(*(s[1] for s in c.opt))
        for i, E in enumerate(ENERGIES):
            news = drift(c, i, calibration_data)
            original = ref[c.day[:4]]["daily"][c.day]["rules"]["joint3"][str(E)]
            require(
                all(
                    abs(news[a] - original[b]) < F(1, 10**11)
                    for a, b in [("power", "power"), ("fa", "false_alarm"), ("signed_loss", "loss")]
                )
                and original["passes"] == news["passes"],
                "original scores",
            )
            dag.append(news)
            opt3, h = c.best_on(i, tri)
            opt4, g = c.four(i)
            original_best, f = c.best_on(i, OLD)
            extra = {
                "old_frozen": c.fixed_old(i),
                "old_retuned": original_best,
                "three_retuned": opt3,
                "four_calibrated": opt4,
                "rank233": c.ranks(i, 233)[0],
                "rank234": c.ranks(i, 234)[0],
                "rank499": c.ranks(i, 499)[0],
                "all_frozen_minimax": c.score(i, minimax[i]),
                "presets3": c.score(i, profiles()[profile_for(c.day)][i]),
                "fixed52": c.score(i, profiles()["fixed52"][i]),
            }
            for name, m in extra.items():
                results.setdefault(name, []).append((c.day, i, m))
                detail.append(
                    dict(
                        day=c.day,
                        keV=E,
                        model=name,
                        oracle=c.beta[i],
                        required=c.target[i],
                        binary_loss_lower=c.binary_bound,
                        **m,
                    )
                )
            decoders.append(
                {
                    "day": c.day,
                    "keV": E,
                    "old_three": compact(f),
                    "new_three": compact(h),
                    "four": compact(g),
                    "preset": profile_for(c.day),
                    "raw_optimal": compact(c.opt[i][1]),
                }
            )
    summary = {k: coverage_summary(v) for k, v in results.items()}
    for key, n in [
        ("old_frozen", 51),
        ("old_retuned", 54),
        ("three_retuned", 55),
        ("four_calibrated", 56),
        ("fixed52", 52),
        ("presets3", 56),
        ("rank234", 56),
        ("rank499", 56),
    ]:
        require(summary[key]["passed_days"] == n, "unexpected coverage " + key)
    require(summary["three_retuned"]["failed"] == [T], "three-label exception")
    # Every smaller reference size fails on one and the same task.
    witness = data[B]
    lower = [witness.ranks(0, m)[0]["power"] for m in range(234)]
    require(max(lower) < FLOOR, "reference lower bound")
    rank = {
        "excludes": list(range(234)),
        "witness": B,
        "keV": 50,
        "best_smaller": lower.index(max(lower)),
        "best_smaller_power": max(lower),
        "power_234": witness.ranks(0, 234)[0]["power"],
    }
    res = {
        "lower_bounds": dual,
        "calibration": bounds,
        "rank": rank,
        "fixed": limits,
        "minimum_binary_bound": min(c.binary_bound for c in data.values()),
        "summary": summary,
    }
    mappings = [
        dict(channel=i, label4=CODES[i], **{f"three_y{j}": str(x) for j, x in enumerate(tri[i])})
        for i in range(128)
    ]
    return {
        "certificate.json": json_text(res, exact=True),
        "summary.json": json_text(summary),
        "bounds.csv": csv_text(rows),
        "drift.csv": csv_text(dag),
        "scores.csv": csv_text(detail),
        "mapping.csv": csv_text(mappings),
        "decoders.csv": csv_text(decoders),
    }


def verify(write=False):
    output = run()
    folder = RESULTS / "robust/results"
    if write:
        folder.mkdir(exist_ok=False)
    for name, content in output.items():
        if write:
            (folder / name).write_text(content, encoding="utf8")
        else:
            require((folder / name).read_text(encoding="utf8") == content, "stale result " + name)
    print("January certificates, 112 tasks, exact coverage and calibration thresholds verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    verify(parser.parse_args().write)
