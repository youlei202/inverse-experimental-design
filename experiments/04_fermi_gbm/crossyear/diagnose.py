"""Descriptive reanalysis after validation. No trial is added or reclassified."""

from fractions import Fraction as F
import csv
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3] / "tests"
sys.path.insert(0, str(ROOT))
from audit import check_fermi as audit
from ied.testing import power

BASE = ROOT.parent / "data/fermi_gbm/crossyear"
RESULTS = ROOT.parent / "results/fermi_gbm/crossyear"
A = F(1, 20)


def optimum(p, q):
    # All empirical p values in these 56 time periods are strictly positive.
    assert min(p) > 0
    rem = A
    h = [F(0)] * len(p)
    for i in sorted(range(len(h)), key=lambda i: -q[i] / p[i]):
        h[i] = min(F(1), rem / p[i])
        rem -= h[i] * p[i]
    assert rem == 0 and sum(x * y for x, y in zip(h, q)) == power(p, q, 1, A)
    return h


def run():
    data = json.loads((BASE / "blocks.json").read_text())
    original = json.loads((RESULTS / "report.json").read_text(), parse_float=F)
    model = audit.load("frozen.json")
    lines = [audit.masses(u["probabilities"]) for u in model["source"]["profiles"]]
    # Normalize serialized LUT rows to remove decimal round-off.
    lut = [audit.masses(row) for row in model["rules"]["joint3"]["lut"]]

    def push(p):
        return tuple(sum(a * b for a, b in zip(p, col)) for col in zip(*lut))

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "date",
            "passed_frozen",
            "binary_loss_lower",
            "energy_keV",
            "false_alarm",
            "power",
            "signed_gap",
            "optimal_loss_with_original_mapping",
            "decoder_can_meet_goal",
            "three_new_labels_suffice",
            "individually_optimal_rejection_channels",
        ]
    )
    for item in data:
        day = item["day"]
        ref = original[day[:4]]["daily"][day]
        p = audit.average([item])
        qs = [tuple((v + w) / 2 for v, w in zip(p, line)) for line in lines]
        gates = [optimum(p, q) for q in qs]
        disjoint = all(u + v <= 1 for u, v in zip(*gates))
        for kev, q, h in zip(("50", "100"), qs, gates):
            chosen = ref["rules"]["joint3"][kev]
            oracle = power(p, q, 1, A)
            assert abs(oracle - chosen["power"] - chosen["loss"]) < F(1, 10**11)
            decoded = power(push(p), push(q), 1, A)
            assert decoded <= oracle
            gap = oracle - decoded
            active = " ".join(str(i) + "@" + str(v) for i, v in enumerate(h) if v)
            writer.writerow(
                [
                    day,
                    int(ref["success"]),
                    float(ref["any_binary_loss_lower"]),
                    kev,
                    float(chosen["false_alarm"]),
                    float(chosen["power"]),
                    float(chosen["loss"]),
                    float(gap),
                    int(gap <= A and decoded >= F(3, 10)),
                    int(disjoint and oracle >= F(3, 10)),
                    active,
                ]
            )
    return buffer.getvalue()


if __name__ == "__main__":
    path = RESULTS / "daily.csv"
    text = run()
    if "--create" in sys.argv:
        with path.open("x") as out:
            out.write(text)
    else:
        assert path.read_text() == text
    for r in csv.DictReader(io.StringIO(text)):
        if r["passed_frozen"] == "0":
            print(
                r["date"],
                r["energy_keV"],
                *[
                    round(100 * float(r[k]), 4)
                    for k in (
                        "false_alarm",
                        "power",
                        "signed_gap",
                        "optimal_loss_with_original_mapping",
                    )
                ],
                r["decoder_can_meet_goal"],
                r["three_new_labels_suffice"],
            )
