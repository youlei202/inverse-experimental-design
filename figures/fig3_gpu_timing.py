"""Figure 3. Empirical response curves and bounds on shared timing labels."""

from pathlib import Path
import csv, sys
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
from matplotlib.colors import LinearSegmentedColormap
from style import Figure, INK, GRAY, BLUE, ORANGE, FAINT, label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/03_gpu_timing"))
from settings import CARDS, PLANS

HERE = ROOT / "data/gpu_timing"


def table(path, name):
    with (path / name).open() as handle:
        return list(csv.DictReader(handle))


def survival():
    total = np.zeros((2, 33), dtype=np.int64)
    for card in CARDS:
        for n, *_ in PLANS:
            s = np.load(HERE / "observations" / card / str(n) / "runs.npz")
            c = s["counts"][:, 0, :, :33]
            alt = s["alt"]
            total[0] += c[alt == 0].sum(axis=0, dtype=np.int64)
            if n == 2:
                total[1] += c[alt == 1].sum(axis=0, dtype=np.int64)
    return np.cumsum(total[:, ::-1], axis=1)[:, ::-1] / total.sum(axis=1, keepdims=True)


def figure(out, data):
    f = Figure(347)

    def title(x, y, letter, text):
        f.panel(letter, x, y)
        f.text(x + 17, y, text, bold=True, size=9.6)

    title(1, 8, "A", "How often a delay occurs")
    ax = f.axes(46, 27, 170, 113)
    ax.set_yscale("log")
    ax.set(
        xlim=(119, 215),
        ylim=(6e-10, 2),
        xlabel="Delay threshold (cycles)",
        ylabel="Fraction reaching threshold",
    )
    ax.set_yticks([1, 1e-3, 1e-6, 1e-9], ["1", r"$10^{-3}$", r"$10^{-6}$", r"$10^{-9}$"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([122, 138, 162, 186, 210])
    for c in [162, 186, 210]:
        ax.axvline(c, ls=(0, (2, 2)), lw=0.55, color=FAINT)
    x = 114 + np.arange(1, 13) * 8
    for series, col, m in zip(survival(), [BLUE, ORANGE], ["o", "s"]):
        ax.plot(x, series[1:13], color=col, lw=1.2, ms=3.6, marker=m, mec="white", mew=0.35)
    label(
        ax,
        191,
        4e-3,
        "90% perturbed",
        ORANGE,
        8.35,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.28),
    )
    label(ax, 146, 2.2e-6, "Background", BLUE, 8.35)
    title(237, 8, "B", "Power after recalibrating one bit")
    sel = [2, 3456, 12288000]
    rc = table(data, "recalibration.csv")
    opt = {(int(b["n"]), int(b["cycles"])): float(b["model_power"]) for b in rc}
    mat = np.array([[opt[n, c] for c in [162, 186, 210]] for n in sel])
    bx = f.diagram(238, 22, 228, 147)
    label(bx, 145, 7, "Flag threshold (cycles)")
    label(bx, 54, 24, "Readings", GRAY, 8.4, "right")
    shades = LinearSegmentedColormap.from_list("ink", ["#f5f8fa", "#adc9dd", "#2c6e9e", "#103e66"])
    for j, c in enumerate([162, 186, 210]):
        label(bx, 89 + j * 55, 24, str(c))
    for k, n in enumerate(sel):
        y = 33 + k * 32
        label(bx, 54, y + 15, f"{n:,}", align="right")
        for j in range(3):
            p = mat[k, j]
            x = 63 + j * 55
            bx.add_patch(Rectangle((x, y), 53, 30, fc=shades(p), ec="none"))
            label(
                bx,
                x + 26.5,
                y + 15,
                f"{100 * p:.1f}%",
                color="white" if p > 0.58 else INK,
                size=9.2,
                bold=k == j,
            )
    title(1, 188, "C", "Detection on two processors")
    cx = f.axes(64, 222, 151, 92)
    rows = table(data, "rates.csv")
    tests = [s[0] for s in PLANS]
    cx.set(xlim=(95.85, 98.4), ylim=(4.5, -0.5), xlabel="Detection probability (%)")
    cx.set_yticks(range(5), [f"{n:,}" for n in tests])
    cx.tick_params(axis="y", length=0, pad=6)
    cx.set_xticks(np.arange(96, 98.1, 0.5), ["96", "96.5", "97", "97.5", "98"])
    cx.spines["left"].set_visible(False)
    cx.grid(axis="x", color="#d8dfe3", lw=0.48)
    f.text(57, 208, "Readings", GRAY, 8.2, align="right")
    cx.plot([], [], "o", color=BLUE, ms=3.9, label="A")
    cx.plot([], [], "s", color=ORANGE, ms=3.8, label="B")
    cx.plot([], [], "|", color=INK, ms=7, mew=1.15, label="Prediction")
    cx.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=3,
        handlelength=1,
        handletextpad=0.3,
        columnspacing=1.25,
        borderaxespad=0,
        fontsize=8.2,
    )
    for i, n in enumerate(tests):
        for name, offset, col, m in [("A", -0.14, BLUE, "o"), ("B", 0.14, ORANGE, "s")]:
            row = next(
                s for s in rows if s["law"] == "signal" and s["card"] == name and int(s["n"]) == n
            )
            v, lo, hi, pr = [
                100 * float(row[k]) for k in ["observed", "lower", "upper", "predicted"]
            ]
            cx.plot([lo, hi], [i + offset] * 2, color=col, lw=1.1)
            cx.plot([v], [i + offset], color=col, ms=3.9, marker=m, mec="white", mew=0.35)
        cx.plot([pr, pr], [i - 0.33, i + 0.33], color=INK, lw=0.9)
    title(237, 188, "D", "Minimum labels for three searches")
    dx = f.diagram(238, 201, 228, 145)
    label(dx, 55, 7, "Longest run", GRAY, 8.2, "right")
    label(dx, 129, 7, "Clock reading (cycles)", GRAY, 8.2)
    label(dx, 211, 7, "Labels", GRAY, 8.2)
    for x, c in zip([96, 128, 160], [162, 186, 210]):
        label(dx, x, 23, str(c), size=8.2)
        dx.plot([x, x], [30, 113], lw=0.6, color="#c4cbd0", ls=(0, (2, 2)), zorder=-1)
    costs = table(data, "costs.csv")
    for j, n in enumerate([4, 3456, 12288000, "Fixed rate"]):
        row = next(
            a for a in costs if int(a["K"]) == 3 and int(a["N"]) == (12288000 if j == 3 else n)
        )
        count = int(row["fixed_strength" if j == 3 else "lower"])
        assert count == [2, 3, 4, 2][j]
        y = 35 + 26 * j + 6 * (j == 3)
        label(dx, 55, y + 9, str(n) if j == 3 else f"{n:,}", align="right")
        edges = [64, 96, 128, 160][:count] + [192]
        for l, r, col in zip(edges, edges[1:], ["#d7e5ef", "#7cacca", "#2e75a7", "#103f66"]):
            dx.add_patch(Rectangle((l + 0.75, y), r - l - 1.5, 18, fc=col, ec="none"))
        label(dx, 211, y + 9, str(count), bold=True, size=10)
    dx.plot([1, 225], [111, 111], lw=0.55, color=FAINT)
    f.save(out, "Timing memory contention over longer runs at decreasing signal strength")


def render(out):
    figure(out / "timing.pdf", ROOT / "results/gpu_timing")
