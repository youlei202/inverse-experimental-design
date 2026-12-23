"""New-data and uncertainty oracles, independent of method examples."""

import csv
import json
import math
import sys
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ied.model import Model, radius
from audit.new_cases import NULL, PLANS, beta

CLASSES = ("cal", "a", "b", "c")
STATES = ("m0", "µ-low", "m2", "middle")


def provide(folder, *, mode="fixed", readout="randomized", scale=1, sampling="empirical"):
    """Create fresh labeled data, allowing the same laws at multiple sample sizes."""
    spec = dict(
        states=list(STATES),
        null=CLASSES[0],
        sampling=sampling,
        confidence="0.975",
        device=dict(labels=2, mode=mode, readout=readout, existing=[0, 0, 0, 1]),
        plans=[
            dict(
                name=f"plan-{i}",
                n=n,
                alpha=str(alpha),
                epsilon="0.01",
                alt=CLASSES[i],
                lengths=[1, 2, 3],
            )
            for i, (_, n, alpha, _) in enumerate(PLANS, 1)
        ],
    )
    data = folder / "observations.csv"
    plan = folder / "plan.json"
    plan.write_text(json.dumps(spec, ensure_ascii=False))
    with data.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", "x", "count"])
        for name, counts in zip(CLASSES, (NULL, *(row[0] for row in PLANS))):
            for state, count in zip(STATES, counts):
                writer.writerow([name, state, count * scale])
    return spec, plan, data


def check_radii():
    cases = 0
    for alphabet in (2, 3, 5, 37, 128):
        for n in (1, 89, 3812, 10**8, 10**23):
            for classes in (1, 4, 7):
                for confidence in (F(1, 4), F(19, 20), F(39, 40), F(99, 100)):
                    r = radius(alphabet, n, classes, confidence)
                    if r < 1:
                        bound = math.log(classes) + alphabet * math.log(2) - 2 * float(n * r * r)
                        assert bound <= math.log(float(1 - confidence))
                    else:
                        assert r == 1
                    cases += 1
    return cases


def check_inputs():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        spec, _, data = provide(folder)
        small = Model(dict(spec, sampling="iid"), data)
        _, _, data = provide(folder, scale=10**7)
        large = Model(dict(spec, sampling="iid"), data)
        for j, (row, row2) in enumerate(zip(small.plans, large.plans)):
            expected = PLANS[j][-1]
            assert row.full == row2.full == expected
            assert row.full_low <= row2.full_low <= expected <= row2.full_high <= row.full_high
            assert row2.e0 < row.e0 and row2.e1 < row.e1
            assert row2.full_low >= row2.alpha
            assert row2.full_high <= 1
            assert beta(row2.p, row2.q, row2.n, row2.fit_at.alpha) >= row2.fit_at.target
        bad = []
        for key, value in (
            ("n", 0),
            ("n", 1.1),
            ("alpha", 1),
            ("epsilon", -1),
            ("design_alpha", "1/2"),
            ("alt", {"a": "2/3"}),
        ):
            item = deepcopy(spec)
            item["plans"][0][key] = value
            bad.append(item)
        for key, value in (("mode", "after-the-fact"), ("labels", 0), ("existing", [1, 1, 1, 1])):
            item = deepcopy(spec)
            item["device"][key] = value
            bad.append(item)
        for item in bad:
            try:
                Model(item, data)
            except ValueError:
                continue
            raise AssertionError(item)
        return len(bad)


if __name__ == "__main__":
    print(dict(valid_radii=check_radii(), invalid_specs_rejected=check_inputs()))
