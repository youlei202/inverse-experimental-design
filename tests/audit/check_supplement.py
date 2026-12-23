"""Check exact posthoc witnesses by using both extrema on a single NP tie."""

import csv
from fractions import Fraction as F
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit.check_fermi import average, beta, close, load, masses


def run():
    data = load("calibration.json")
    holdout = load("validation/blocks.json")
    populations = {
        "calibration": data["blocks"],
        "heldout_pool": holdout,
        **{x["day"]: [x] for x in holdout},
    }
    sources = [masses(r["probabilities"]) for r in data["source"]["profiles"]]
    size = F(1, 20)
    with (ROOT.parent / "results/fermi_gbm/fermi/supplement/posthoc_bounds.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert list(populations) == [r["sample"] for r in rows]
    for row in rows:
        key = row["sample"]
        p = average(populations[key])
        a, b = [tuple((x + y) / 2 for x, y in zip(p, r)) for r in sources]
        v, w = beta(p, a, 1, size), beta(p, b, 1, size)
        t = F(row["weight_fraction"])
        assert 0 < t < 1 and row["exact"] == "True"
        mix = tuple(t * x + (1 - t) * y for x, y in zip(a, b))
        lower = t * v + (1 - t) * w - beta(p, mix, 1, size)
        assert lower == F(row["lower_fraction"]) == F(row["upper_fraction"])
        assert min(v, w) - 2 * size >= lower
        close(100 * (min(v, w) - 2 * size), F(row["opposite_lower_pp"]))
        close(100 * lower, F(row["lower_pp"]))
        close(100 * lower, F(row["upper_pp"]))
        close(t, F(row["mix_weight_50"]))
        # Fill tied likelihood ratios in the most and least favorable order
        # for task A. Convexity attains any intermediate a-power, on the same
        # exposed face of the NP region. No optimization search is reused.
        powers = []
        for sign in (-1, 1):
            free, power = size, F(0)
            for i in sorted(
                range(len(p)), key=lambda i: (mix[i] / p[i], sign * a[i] / p[i]), reverse=True
            ):
                used = min(free, p[i])
                power += a[i] * used / p[i]
                free -= used
                if free == 0:
                    break
            powers.append(power)
        assert powers[0] <= v - lower <= powers[1]
        if len(populations[key]) > 1:
            print(key, float(100 * lower))
    print("exact optimal common bit verified", len(rows))


if __name__ == "__main__":
    run()
