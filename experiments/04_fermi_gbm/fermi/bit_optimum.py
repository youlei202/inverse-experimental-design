"""Post-validation exact sensitivity calculation. Never writes a deployed test.

For two single-observation tests of common size, certify the minimax regret
over randomized binary channels if the common-preference branch wins. The
algorithm returns bounds if the other branch cannot be ruled out.
"""

import csv
from fractions import Fraction as F
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[3] / "data/fermi_gbm/fermi"
ZERO, ONE = F(0), F(1)


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def blend(t, u, v):
    return tuple(t * a + (1 - t) * b for a, b in zip(u, v))


def normalize(xs):
    total = sum(xs)
    if min(xs) < 0 or total <= 0:
        raise ValueError("Invalid masses")
    return tuple(F(x) / total for x in xs)


def gate(p, q, alpha):
    left = alpha
    h = [ZERO] * len(p)
    for i in sorted(range(len(p)), key=lambda j: q[j] / p[j], reverse=True):
        used = min(left, p[i])
        h[i] = used / p[i]
        left -= used
        if not left:
            break
    assert left == 0
    return tuple(h)


def solve(p, q, r, alpha):
    if not (len(p) == len(q) == len(r) and min(p) > 0 and 0 < alpha < 1):
        raise ValueError("Require positive common null and a common test size")
    if not all(min(row) >= 0 and sum(row) == 1 for row in (p, q, r)):
        raise ValueError("Expected normalized rational distributions")
    beta = (dot(q, gate(p, q, alpha)), dot(r, gate(p, r, alpha)))

    def support(t):
        h = gate(p, blend(t, q, r), alpha)
        a = beta[0] - dot(q, h)
        b = beta[1] - dot(r, h)
        return (a - b, b, h)

    # Each support is an affine function h -> b+s*t of the mixture weight t.
    # The lower envelope is concave. A common rule attains the envelope for
    # t if it is most powerful against the mixture t*q + (1-t)*r.
    left, right = support(ZERO), support(ONE)
    if left[0] == 0 or right[0] == 0:
        t = ZERO if left[0] == 0 else ONE
        h = support(t)[2]
    else:
        assert left[0] > 0 > right[0]
        while True:
            t = (right[1] - left[1]) / (left[0] - right[0])
            assert 0 < t < 1
            new = support(t)
            if new[1] + new[0] * t == left[1] + left[0] * t:
                # The two gates both optimize at t. Balance their regrets.
                mix = -right[0] / (left[0] - right[0])
                h = blend(mix, left[2], right[2])
                break
            if new[0] == 0:
                h = new[2]
                break
            assert right[0] < new[0] < left[0]
            if new[0] > 0:
                left = new
            else:
                right = new
    mix = blend(t, q, r)
    same = t * beta[0] + (1 - t) * beta[1] - dot(mix, gate(p, mix, alpha))
    assert dot(p, h) == alpha and min(h) >= 0 and max(h) <= 1
    assert same == beta[0] - dot(q, h) == beta[1] - dot(r, h)
    opposite = max(ZERO, min(beta) - 2 * alpha)
    return dict(
        lower=min(same, opposite), upper=same, weight=t, opposite=opposite, exact=opposite >= same
    )


def run(folder):
    calibration = json.loads((HERE / "calibration.json").read_text(), parse_float=F)
    samples = json.loads((HERE / "validation/blocks.json").read_text())
    signals = [normalize(row["probabilities"]) for row in calibration["source"]["profiles"]]
    protocol = json.loads((HERE / "protocol.json").read_text(), parse_float=F)
    assert protocol["n"] == 1 and protocol["replacement"] == F(1, 2)
    sets = {"calibration": calibration["blocks"], "heldout_pool": samples}
    sets.update({s["day"]: [s] for s in samples})
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "posthoc_bounds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sample",
                "exact",
                "lower_pp",
                "upper_pp",
                "mix_weight_50",
                "opposite_lower_pp",
                "lower_fraction",
                "upper_fraction",
                "weight_fraction",
            ]
        )
        for key, rows in sets.items():
            p = tuple(
                sum(col) / len(rows) for col in zip(*(normalize(row["counts"]) for row in rows))
            )
            q, r = [blend(F(1, 2), p, line) for line in signals]
            res = solve(p, q, r, protocol["alpha"])
            writer.writerow(
                [
                    key,
                    res["exact"],
                    float(100 * res["lower"]),
                    float(100 * res["upper"]),
                    float(res["weight"]),
                    float(100 * res["opposite"]),
                    res["lower"],
                    res["upper"],
                    res["weight"],
                ]
            )
            if len(rows) > 1:
                print(key, res["exact"], float(100 * res["lower"]), float(100 * res["upper"]))


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/fermi/bounds"))
