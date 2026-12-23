"""Second derivation from source tables, without importing policy or evaluation code.

Check NP bounds, compressed decision vectors, the support-function certificate,
random-reference powers (order statistics), and the post-validation exception.
"""

import csv
import json
import sys
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "data/fermi_gbm"
R = REPO / "results/fermi_gbm/robust"
sys.path.insert(0, str(REPO / "tests"))
from audit.new_cases import aggregate, beta, masses

a = F(1, 20)
floor = F(3, 10)


def read(path):
    return json.loads(path.read_text(), parse_float=F)


def table(path):
    with path.open(newline="") as inp:
        return list(csv.DictReader(inp))


def rule(string, n):
    ret = [F(0)] * n
    for bit in string.split():
        i, v = bit.split("@")
        ret[int(i)] = F(v)
    assert min(ret) >= 0 and max(ret) <= 1
    return tuple(ret)


def inner(x, y):
    return sum(u * v for u, v in zip(x, y, strict=True))


def close(x, y):
    assert abs(F(x) - F(y)) < F(1, 10**10), (float(x), float(y))


def codes(x):
    if x in (31, 32, 33, 34):
        return 1
    if 47 <= x <= 53:
        return 2
    return 3 if x in (30, 35, 36, 45, 46) else 0


@lru_cache(maxsize=512)
def order_counts(n, top, r):
    # Number of r-subsets of an ordered population of n+1 objects whose
    # (h+1)th element is among the first 'top'. Integer tails, numerator only.
    total = comb(n + 1, r)
    ans = []
    for h in range((r + 19) // 20):
        total -= comb(top, h) * comb(n + 1 - top, r - h)
        ans.append(total)
    return ans


def inserted(counts, m):
    # Insert one distinguished object into a tier. Its position in an
    # unconditionally drawn set, conditioned on inclusion, gives the rank test.
    n = sum(counts)
    prefix = 0
    values = []
    M = m + 1
    for count in counts:
        left = order_counts(n, prefix, M)
        right = order_counts(n, prefix + count + 1, M)
        numerator = sum((y - x) * min(20, M - 20 * h) for h, (x, y) in enumerate(zip(left, right)))
        v = F(numerator, 20 * (count + 1) * comb(n, m))
        assert 0 <= v <= 1
        values.append(v)
        prefix += count
    return values


def rank_score(n, s, m, j):
    k = j + 1
    mass = lambda row: (row[k], row[3], sum(row) - row[k] - row[3])
    return (a + inner(mass(s), inserted(mass(n), m))) / 2


def calculate():
    assert __debug__
    jan = read(ROOT / "crossyear/blocks.json")
    feb = read(ROOT / "robust/february/blocks.json")
    reports = read(R / "february/report.json")
    archive = [x for x in jan + feb if "counts" in x]
    pack = {r["day"]: r for r in table(R / "packing.csv")}
    assert len(archive) == len(pack) == len({r["sha256"] for r in archive}) == 111
    model = read(ROOT / "fermi/frozen.json")
    S = [masses(line["probabilities"]) for line in model["source"]["profiles"]]
    K = [[F(codes(x) == i) for i in range(4)] for x in range(128)]
    SH = [aggregate(s, K) for s in S]
    mapping = table(R / "results/mapping.csv")
    assert all(
        int(r["label4"]) == codes(i) and int(r["channel"]) == i for i, r in enumerate(mapping)
    )
    W = [[F(row["three_y" + str(i)]) for i in range(3)] for row in mapping]
    W0 = [masses(row) for row in model["rules"]["joint3"]["lut"]]
    lines = table(R / "results/decoders.csv")
    dec = {(r["day"], int(r["keV"])): r for r in lines}
    checks = {(r["day"], int(r["keV"]), r["model"]): r for r in table(R / "results/scores.csv")}
    cert = read(R / "results/certificate.json")
    info = {}
    q0 = [masses(x["counts"]) for x in read(ROOT / "fermi/calibration.json")["blocks"]]
    cal = [sum(v) / len(q0) for v in zip(*q0)]
    h0 = [[r[i + 1] for r in W0] for i in (0, 1)]
    radius = []
    for j in (0, 1):
        q = masses([b + s for b, s in zip(cal, S[j])])
        # Exact right derivatives supplied by the marginal channel.
        i = (30, 45)[j]
        lam = q[i] / cal[i]
        v = beta(cal, q, 1, a)
        if v != a * lam + sum(max(0, y - lam * x) for x, y in zip(cal, q)):
            lam = next(
                y / x
                for x, y in zip(cal, q)
                if v == a * (y / x) + sum(max(0, b - (y / x) * z) for z, b in zip(cal, q))
            )
        pwr = inner(q, h0[j])
        safe = a - inner(cal, h0[j])
        assert min(h0[j]) == 0 and max(h0[j]) == 1
        assert sum(z for z, g in zip(cal, h0[j]) if g == 0) > safe
        assert min(2 * (pwr - floor), (a - (v - pwr)) / lam) > safe
        radius.append(
            {
                "energy": (50, 100)[j],
                "TV": safe,
                "lambda0": lam,
                "loss_ceiling": v - pwr + lam * safe,
            }
        )
    extra = {}
    for block in archive:
        day = block["day"]
        N = block["events"]
        p = masses(block["counts"])
        n = tuple(map(int, aggregate(block["counts"], K)))
        assert tuple(n) == tuple(int(pack[day]["y" + str(i)]) for i in range(4))
        assert int(pack[day]["bytes"]) == (N + 3) // 4
        qq = [tuple((v + w) / 2 for v, w in zip(p, s)) for s in S]
        V = [beta(p, q, 1, a) for q in qq]
        info[day] = (p, qq, V, n)
        if "-01-" in day:
            for j, energy in enumerate((50, 100)):
                row = dec[(day, energy)]
                q = qq[j]
                for matrix, field, name in [
                    (W0, "old_three", "old_retuned"),
                    (W, "new_three", "three_retuned"),
                    (K, "four", "four_calibrated"),
                ]:
                    P = aggregate(p, matrix)
                    Q = aggregate(q, matrix)
                    r = rule(row[field], len(P))
                    size, val = inner(r, P), inner(r, Q)
                    if len(P) == 3:
                        assert val == beta(P, Q, 1, a)
                    else:
                        assert size <= F(97, 2000) and val >= max(floor, V[j] - a)
                    ref = checks[day, energy, name]
                    close(size, ref["fa"])
                    close(val, ref["power"])
                    assert (ref["passes"] == "True") == (size <= a and val >= max(floor, V[j] - a))
                for m in (233, 234, 499):
                    result = rank_score(n, SH[j], m, j)
                    close(result, checks[day, energy, "rank" + str(m)]["power"])
                    assert m < 234 or result >= max(floor, V[j] - a)
                for key in ("fixed52", "presets3", "all_frozen_minimax"):
                    if key == "all_frozen_minimax":
                        r = rule(cert["fixed"]["minimax"][j]["rule"], 128)
                    else:
                        kind = row["preset"] if key == "presets3" else "fixed52"
                        r = rule(cert["fixed"]["presets"][kind][j], 128)
                    ref = checks[day, energy, key]
                    close(inner(p, r), ref["fa"])
                    close(inner(q, r), ref["power"])
        else:
            report = reports["days"][day]
            for j in [0, 1]:
                close(V[j], report["full"][j])
                for m in (234, 499):
                    value = rank_score(n, SH[j], m, j)
                    r = report["reference" + str(m)]["by_energy"][j]
                    close(value, r["power"])
                    assert F(r["fa"]) == a and r["passes"] == (value >= max(floor, V[j] - a))
            if day == "2026-02-11":
                dist = masses(n)
                for j in (0, 1):
                    best = beta(dist, aggregate(qq[j], K), 1, a)
                    relaxed = (a + beta(dist, SH[j], 1, a + F(499, N))) / 2
                    extra[str((50, 100)[j])] = {
                        "best_loss": V[j] - best,
                        "lower_loss_with_499": V[j] - relaxed,
                        "size_mass": dist[j + 1] + dist[3],
                        "full": V[j],
                    }
                assert extra["100"]["lower_loss_with_499"] > a

    t = "2025-01-18"
    u = "2026-01-20"
    p, qt, vt, nt = info[t]
    r, _qu, vu, nu = info[u]
    assert all(rank_score(nu, SH[0], m, 0) < floor for m in range(234))
    # Stronger numerical version with a loss allowance of 5.005 percentage points.
    eps = F(1001, 20000)
    mu = (F("10.98"), F("13.77"))
    for i in [0, 1]:
        assert 2 * max(floor, vu[i] - eps) - a >= mu[i] * (a + F(499, sum(nu)))

    def support(vec, l1, l2):
        acc = F(0)
        for x, mass in enumerate(vec):
            d = [S[j][x] - mu[j] * r[x] for j in (0, 1)]
            assert 2 * d[0] + d[1] < 0
            acc += max(0, mass + l1 * d[0], mass + l2 * d[1])
        return acc

    outside = 1 - support(p, F(2, 5), F(8, 25))
    rho = F(29, 500)
    assert outside * rho > a + F(499, sum(nt))
    src = [x + F(3, 5) * y for x, y in zip(*S)]
    hi = support(src, F(103, 100), F(69, 200))
    lo = sum(c * (2 * max(floor, v - eps) - a - rho) / (1 - rho) for v, c in zip(vt, (1, F(3, 5))))
    assert lo > hi
    c3 = cert["lower_bounds"]["three_labels"]
    assert hi == F(c3["upper"]) and outside == F(c3["remaining_min"])
    for item in cert["fixed"]["matching"] + cert["fixed"]["triangles"]:
        upper = beta(info[item["null_day"]][0], info[item["target_day"]][1][0], 1, a)
        assert upper == F(item["upper"]) and upper < max(floor, info[item["target_day"]][2][0] - a)
    for j, b in enumerate(cert["fixed"]["minimax"]):
        upper = beta(info[b["null_day"]][0], qt[j], 1, a)
        assert vt[j] - upper == F(b["sharp_loss"])
    return {
        "packets": sum(int(z["events"]) for z in pack.values()),
        "payload_bytes": sum(int(z["bytes"]) for z in pack.values()),
        "original_tv": radius,
        "stronger_three_label_exclusion": {
            "epsilon": eps,
            "needed": lo,
            "upper": hi,
            "gap": lo - hi,
        },
        "february_11_posthoc": extra,
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Assertions required")
    details = calculate()
    report = json.dumps(details, indent=2, sort_keys=True, default=float) + "\n"
    path = R / "review.json"
    if "--create" in sys.argv:
        with path.open("x") as out:
            out.write(report)
    else:
        assert path.read_text() == report
    print(
        "Independent NP, order statistic and two-day checks passed. Verified 111 available histograms."
    )
