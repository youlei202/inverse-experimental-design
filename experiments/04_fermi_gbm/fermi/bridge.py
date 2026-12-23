"""Reproduce the two Fermi design budgets using the general IED method.

Only the seven calibration histograms and the frozen response templates are
used here. This is a finite-model cross-check, not an additional validation.
"""

import csv
from fractions import Fraction
import json
from math import lcm
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[3] / "data/fermi_gbm/fermi"
from ied.model import Model
from ied.search import Search


def export(folder):
    observed = json.loads((HERE / "calibration.json").read_text())
    frozen = json.loads((HERE / "frozen.json").read_text())
    protocol = frozen["protocol"]
    days = observed["blocks"]
    # Treat each day as its own class so that dates rather than photons
    # receive equal weight. Response weights are exactly model inputs.
    classes = {r["day"]: r["counts"] for r in days}
    null = {key: f"1/{len(days)}" for key in classes}
    plans = []
    for row in observed["source"]["profiles"]:
        weights = [Fraction(x) for x in row["probabilities"]]
        unit = lcm(*(w.denominator for w in weights))
        name = f"DRM_{row['source_keV']}"
        classes[name] = [int(w * unit) for w in weights]
        alt = {k: str(Fraction(w) / 2) for k, w in null.items()}
        alt[name] = "1/2"
        plans.append(
            dict(
                name=name,
                alt=alt,
                n=1,
                alpha=protocol["alpha"],
                design_alpha=protocol["guard"],
                epsilon=protocol["epsilon"],
                min_power=protocol["power_floor"],
            )
        )
    spec = dict(
        states=list(map(str, range(128))),
        null=null,
        plans=plans,
        device=dict(labels=2, mode="fixed", readout="randomized"),
        sampling="empirical",
        confidence=0.975,
        search=dict(partitions=0, nodes=100, exact_context=0),
    )
    folder.mkdir(exist_ok=True, parents=True)
    csv_path = folder / "counts.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", "x", "count"])
        for label, counts in classes.items():
            writer.writerows((label, x, n) for x, n in enumerate(counts) if n)
    (folder / "plan.json").write_text(json.dumps(spec, indent=2) + "\n")
    return spec, csv_path, frozen


def check(folder):
    spec, csv_path, frozen = export(folder)
    model = Model(spec, csv_path)
    for t, b in zip(model.plans, frozen["forecast"]["oracle"]):
        assert abs(float(t.full) - b) < 1e-12
    result = Search(model).run()
    for mode, minimum in (("fixed", 3), ("switch", 2)):
        for budget in (minimum - 1, minimum):
            _, choices, (bound, source) = next(
                x for x in result.configurations(budget) if x[0] == mode
            )
            worst = max(c.gap for c in choices)
            if budget == minimum:
                assert worst <= 0, (mode, budget, choices[0])
            else:
                assert bound > 0, (mode, budget, source)
            print(
                f"{mode} / {budget} labels: lower={float(bound):.8f}"
                f" ({source}), feasible upper={float(worst):.8f}"
            )


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/fermi/inputs"))
