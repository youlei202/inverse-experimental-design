"""Generate the README diagrams and publish previews of the paper figures."""

import csv
from fractions import Fraction as F
import json
from pathlib import Path
import shutil
from xml.sax.saxutils import escape

from ied import power
from ied.bounds import roc_bound
from ied.model import Point
from ied.robust import power_losses

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
NAVY = "#102837"
MUTED = "#b8cbd3"
TEAL = "#6be1d0"
AMBER = "#ffb55d"
WHITE = "#f6fcff"


class Diagram:
    def __init__(self, height, background, title, description, width=1120):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
            f"<title>{escape(title)}</title><desc>{escape(description)}</desc>",
            '<style>text {font-family: "Helvetica Neue",Arial,"Liberation Sans",sans-serif;font-variant-numeric:tabular-nums}</style>',
        ]
        self.box(0, 0, width, height, background, 12)

    def text(self, x, y, body, size, color=WHITE, weight=400, anchor="start"):
        self.items.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}" fill="{color}">{escape(str(body))}</text>'
        )

    def line(self, x, y, x1, y1, color, thickness=1, dash="none"):
        self.items.append(
            f'<path d="M{x},{y} L{x1},{y1}" stroke="{color}" stroke-width="{thickness}" stroke-dasharray="{dash}"/>'
        )

    def box(self, x, y, w, h, color, r=0):
        self.items.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>'
        )

    def save(self, name):
        (ASSETS / name).write_text("\n".join([*self.items, "</svg>", ""]), encoding="utf-8")


def conflict(compact=False):
    """Compare two dedicated flags and the entire shared threshold family."""
    p = (F(80, 100), F(16, 100), F(4, 100))
    q = (F(10, 100), F(40, 100), F(50, 100))
    plans = [(p, q, n, F(1, 25)) for n in (1, 2)]
    points = [Point(*args, power(*args)) for args in plans]
    lo, hi, flag, _ = roc_bound(points, F(1, 10**11), 2000)
    assert hi - lo < F(1, 10**10)
    d = Diagram(
        728 if compact else 365,
        NAVY,
        "Why two optimal bits cannot share one meaning",
        "At a 4% false alarm limit the middle reading must be ignored for a single reading but flagged for a pair. The best common bit costs 26.74 percentage points of power.",
        width=560 if compact else 1120,
    )
    d.text(36, 48, "When the test is known", 27, WHITE, 700)
    d.text(36, 79, "A different bit for each run length", 20, MUTED)
    if compact:
        d.line(36, 360, 524, 360, "#3d5361", 1.3)
    else:
        d.line(552, 33, 552, 331, "#3d5361", 1.3)
    d.text(36, 132, "Test", 19, MUTED)
    centers = [266, 368, 470]
    for x, label in zip(centers, ["Low", "Middle", "High"]):
        d.text(x, 132, label, 19, MUTED, 400, "middle")
    for j, (bits, name, col) in enumerate(
        [([0, 0, 1], "One reading", TEAL), ([0, 1, 1], "Two readings", AMBER)]
    ):
        y = 177 + j * 74
        d.text(36, y + 7, name, 22, col, 700)
        for x, b in zip(centers, bits):
            d.box(x - 47, y - 28, 94, 56, col if b else "#233f50", 5)
            d.text(x, y + 9, b, 26, NAVY if b else MUTED, 700, "middle")
    d.text(36, 326, "For a pair, both bits must be 1 to detect a signal.", 20, WHITE)
    if compact:
        d.items.append('<g transform="translate(-557 360)">')
    d.text(593, 48, "When the tests share a bit", 27, WHITE, 700)
    d.text(593, 79, "Power loss in percentage points", 20, MUTED)
    x0, w, y0, h = 632, 438, 266, 155
    for level in range(0, 41, 10):
        y = y0 - h * level / 40
        d.line(x0, y, x0 + w, y, "#416070" if level else "#91aab6")
        d.text(x0 - 13, y + 6, level, 17, MUTED, 400, "end")
    for i in range(5):
        d.text(x0 + i * w / 4, y0 + 27, f"{i * 25}%", 17, MUTED, 400, "middle")
    d.text(x0 + w / 2, 331, "Chance of flagging a middle reading", 20, WHITE, 400, "middle")
    curves = [[], []]
    for i in range(201):
        r = F(i, 200)
        for line, value in zip(curves, power_losses(((1, 0), (1 - r, r), (0, 1)), plans)):
            line.append(f"{x0 + float(r) * w:.2f},{y0 - float(value) * 100 * h / 40:.2f}")
    for pts, col, dash in zip(curves, [TEAL, AMBER], ["none", "9 5"]):
        d.items.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="4" stroke-dasharray="{dash}" stroke-linejoin="round"/>'
        )
    x, y = x0 + float(flag[1]) * w, y0 - float(hi) * 100 * h / 40
    d.line(x, y, x, y0, MUTED, 1.3, "4 4")
    d.items.append(
        f'<circle cx="{x}" cy="{y}" r="6.5" fill="{WHITE}" stroke="{NAVY}" stroke-width="2.5"/>'
    )
    d.text(x, 132, f"{100 * float(hi):.2f} pp", 22, WHITE, 700, "middle")
    d.text(702, 253, "One", 18, TEAL, 700)
    d.text(944, 253, "Two", 18, AMBER, 700)
    if compact:
        d.items.append("</g>")
    d.save("shared-bit-mobile.svg" if compact else "shared-bit.svg")


def partitions():
    """Read the three threshold sets and the fixed-strength control from Fig. 3."""
    timing = ROOT / "results/gpu_timing"
    with (timing / "costs.csv").open(newline="") as stream:
        costs = {int(r["N"]): r for r in csv.DictReader(stream) if r["K"] == "3"}
    thresholds = {
        p["n"]: p["cycles"] for p in json.loads((timing / "bounds.json").read_text())["plans"]
    }
    cuts = sorted(set(thresholds.values()))
    d = Diagram(
        314,
        "#f3f7f9",
        "The clock intervals that the readout must distinguish",
        "The three lists require two, three and four labels for increasingly rare perturbations. At fixed strength two labels suffice over all five lengths.",
    )
    gray = "#455e6c"
    d.text(32, 43, "Run lengths", 21, NAVY, 700)
    d.text(576, 34, "Time per reading (cycles)", 21, NAVY, 700, "middle")
    d.text(906, 43, "Labels", 21, NAVY, 700, "middle")
    d.text(1037, 43, "Fixed bits", 21, NAVY, 700, "middle")
    for i, c in enumerate(cuts, 1):
        x = 328 + i * 124
        d.text(x, 65, c, 18, gray, 400, "middle")
        d.line(x, 71, x, 294, "#8da5b1", 1.2, "3 3")
    for j, menu in enumerate([(2, 3, 4), (2, 3, 3456), (2, 3456, 12288000), None]):
        row = costs[max(menu) if menu else max(costs)]
        count = int(row["lower"] if menu else row["fixed_strength"])
        y = 98 + j * 51 + 10 * (menu is None)
        chosen = sorted({thresholds[n] for n in menu}) if menu else [thresholds[2]]
        assert count == len(chosen) + 1 and row["lower"] == row["upper"]
        title = "  /  ".join(f"{n:,}" for n in menu) if menu else "Fixed rate, all lengths"
        d.text(32, y + 7, title, 21, NAVY, 400)
        edges = [328] + [328 + 124 * (1 + cuts.index(c)) for c in chosen] + [824]
        for left, right, fill in zip(
            edges, edges[1:], ["#b9dbe5", "#5eaab6", "#157984", "#123d56"]
        ):
            d.box(left + 2, y - 17, right - left - 4, 34, fill, 3)
        d.text(906, y + 8, count, 26, NAVY, 700, "middle")
        d.text(1037, y + 8, (count - 1).bit_length(), 24, gray, 400, "middle")
    d.line(32, 231, 1088, 231, "#b5cad3", 1.2)
    d.save("clock-labels.svg")


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True, parents=True)
    conflict()
    conflict(compact=True)
    partitions()
    for name in ("conflict", "growth", "timing", "gbm", "cost", "gpu"):
        shutil.copyfile(ROOT / "build/figures" / f"{name}.png", ASSETS / f"{name}.png")
