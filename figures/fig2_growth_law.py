"""The transition and the finite grid of worst-case costs in Fig. 2."""

import csv
from pathlib import Path
import math
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from style import Figure, label, BLUE, ORANGE, INK, GRAY, FAINT


def render(dest):
    source = Path(__file__).resolve().parents[1]

    def read(name):
        with (source / "results/growth_law" / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    points = {
        (r["shape"], int(r["K"]), int(r["log2_N"])): (int(r["lower"]), int(r["upper"]))
        for r in read("grid.csv")
        if r["kind"] == "prefix"
    }
    assert len(points) == 3 * 24 * 193
    for (shape, k, m), (lo, hi) in points.items():
        assert 2 <= lo <= hi <= k + 1
        if shape != "fine":
            assert lo == hi
    controls = read("controls.csv")
    assert len(controls) == 6 and all(int(v["minimum_labels"]) == 2 for v in controls)
    transition = read("transition.csv")
    rules = [r for r in transition if r["alt"] == "1"]
    assert [int(r["n"]) for r in rules] == [64, 16384] + 3 * [32768]
    assert [r["rule"] for r in rules] == ["bit"] * 3 + ["three", "full_witness"]
    assert len({r["stream"] for r in rules[2:]}) == 1
    assert len(transition) == 10 and all(int(r["trials"]) == 65536 for r in transition)
    mvals = np.arange(6, 199)
    kvals = np.arange(1, 25)
    xticks = [6, 38, 70, 102, 134, 166, 198]
    kticks = [1, 4, 8, 12, 16, 20, 24]
    xlabel = r"Run length limit, $\log_2 N$"
    klabel = r"Plan limit, $K$"

    f = Figure(378)
    # A. The 99% simultaneous intervals use all ten comparisons of size
    # and power. Only the five power comparisons appear on this axis.
    f.panel("A", 2, 8)
    a = f.axes(100, 26, 128, 125)
    a.set(
        xlim=(85, 100), ylim=(-0.56, 4.5), xticks=[85, 90, 95, 100], yticks=[], xlabel="Power (%)"
    )
    a.spines["left"].set_visible(False)
    a.axhline(2.5, xmin=-0.735, xmax=1, lw=0.5, color=FAINT, clip_on=False)
    bench = 100 * float(rules[-1]["power"]) - 5
    assert 93.7294 < bench < 93.7295
    a.vlines(bench, -0.56, 2.5, lw=0.87, ls=(0, (3, 1.8)), color=ORANGE)
    label(a, bench - 0.56, 0.12, f"At least\n{bench:.2f}%", ORANGE, 8.15, align="right")
    for x, name, align in ((48, "Length", "right"), (55, "Readout", "left")):
        f.text(x, 15, name, GRAY, 8.1, align, True)
    for i, row in enumerate(rules):
        n = int(row["n"])
        y = 4 - i
        record = {"bit": "1 bit", "three": "3 labels", "full_witness": "Full data"}[row["rule"]]
        label(
            a, -52 / 128, y, f"{n:,}", size=8.15, align="right", transform=a.get_yaxis_transform()
        )
        label(a, -45 / 128, y, record, size=8.15, align="left", transform=a.get_yaxis_transform())
        observed = 100 * int(row["rejected"]) / int(row["trials"])
        err = 100 * float(row["simultaneous_bound"])
        assert abs(err - 100 * math.sqrt(math.log(2 * 10 / 0.01) / (2 * 65536))) < 1e-10
        a.errorbar(
            observed,
            y - 0.122,
            xerr=err,
            fmt="o",
            color=BLUE,
            ms=3.9,
            mew=0.8,
            elinewidth=0.9,
            capsize=1.75,
            capthick=0.8,
        )
        a.plot(
            100 * float(row["power"]), y + 0.122, ls="none", marker="D", ms=3.7, mfc=INK, mec="none"
        )
    f.line(103, 15, 103, 15, marker="D", ms=3.7, color=INK, mew=0)
    f.text(110, 15, "Calculated", size=8.1)
    f.line(164, 15, 176, 15, color=BLUE, marker="|", ms=3.5, lw=0.9, mew=0.8)
    f.line(170, 15, 170, 15, marker="o", ms=3.9, color=BLUE, mew=0)
    f.text(181, 15, "Simulated", size=8.1)

    # B. The sets at or above each level are nested rectangles. Fill them
    # successively, avoiding the white seams created by tiled PDF viewers.
    f.panel("B", 245, 8)
    cols = LinearSegmentedColormap.from_list(
        "labels", ["#eef5ee", "#b8dfd1", "#57b6b5", "#207ea3", "#1a416e", "#101e3f"], N=17
    )(np.linspace(0, 1, 17))
    vals = np.array([[points["regular", k, m][0] for m in mvals] for k in kvals])
    assert np.array_equal(np.unique(vals), np.arange(2, 19))
    a = f.axes(282, 29, 166, 122)
    for level, color in enumerate(cols, start=2):
        i, j = np.argwhere(vals >= level).min(axis=0)
        assert np.all(vals[i:, j:] >= level)
        a.add_patch(Rectangle((5.5 + j, 0.5 + i), 193 - j, 24 - i, ec="none", fc=color))
        if level % 2 == 0 and level < 18:
            label(
                a,
                6 + j + (4 if level == 2 else 5.5),
                1 + i + 1.9,
                str(level),
                INK if level < 12 else "white",
                size=7.65,
            )
    a.annotate(
        "18",
        (196.5, 22.65),
        xytext=(10, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        size=7.75,
        arrowprops=dict(arrowstyle="-", lw=0.65, color=INK, shrinkA=1.5, shrinkB=0),
    )
    a.set(
        xlim=(5.5, 198.5),
        ylim=(0.5, 24.5),
        xticks=xticks,
        yticks=kticks,
        xlabel=xlabel,
        ylabel=klabel,
    )
    cb = f.axes(337, 5, 118, 7)
    for i, color in enumerate(cols):
        cb.add_patch(Rectangle((i - 0.5, 0), 17 - i, 1, ec="none", fc=color))
    cb.set(
        xlim=(-0.5, 16.5),
        ylim=(0, 1),
        yticks=[],
        xticks=range(0, 17, 4),
        xticklabels=range(2, 19, 4),
    )
    cb.tick_params(length=0, pad=2, labelsize=7.85)
    for spine in cb.spines.values():
        spine.set_visible(False)
    f.text(328, 12, "Regular spacing\n(labels)", align="right", size=8.4)

    # C and D. Two slices. The ribbon follows integer bounds, never a
    # confidence interval. Black in D indicates exact three-way coincidence.
    f.panel("C", 2, 198)
    f.panel("D", 245, 198)
    f.text(137, 199, r"$K=24$", size=9, align="center")
    f.text(369, 199, r"$N=2^{198}$", size=9, align="center")
    band = "#dcdde4"
    edge = "#747582"
    pattern = (0, (3, 1.45))
    for j, x in enumerate((mvals, kvals)):
        a = f.axes(37 if not j else 282, 214, 201 if not j else 170, 107)

        def series(name):
            return np.array([points[name, 24, v] if not j else points[name, v, 198] for v in x]).T

        lo, hi = series("fine")
        regular = series("regular")[0]
        irregular = series("irregular")[0]
        a.fill_between(x, lo, hi, step="post", color=band, lw=0, zorder=-1)
        for v in (hi, lo):
            a.step(x, v, where="post", color=edge, lw=0.75)
        a.axhline(2, color=GRAY, lw=1.05, ls=(0, (1.1, 1.75)), zorder=0)
        if j:
            assert np.array_equal(regular[:15], irregular[:15])
            assert np.array_equal(regular[:15], lo[:15]) and np.array_equal(lo[:15], hi[:15])
            a.step(x[:15], regular[:15], where="post", color=INK, lw=1.45, zorder=2)
            label(a, 6.3, 13.4, "All three\nspacings", size=8.3)
            start = 14
        else:
            start = 0
        a.step(x[start:], regular[start:], where="post", color=BLUE, lw=1.65, zorder=3)
        a.step(
            x[start:], irregular[start:], where="post", color=ORANGE, ls=pattern, lw=1.35, zorder=4
        )
        a.set(
            xlim=(x[0], x[-1]),
            ylim=(0.55, 22.2),
            xticks=xticks if not j else kticks,
            yticks=[2, 6, 10, 14, 18, 21],
            xlabel=xlabel if not j else klabel,
        )
        if not j:
            a.set_ylabel("Labels for the hardest list")
            a.annotate(
                "Regular spacing\n" + r"First split at $2^{15}$",
                (15, 2.85),
                xytext=(13, 14.7),
                ha="left",
                va="center",
                size=8.15,
                color=GRAY,
                arrowprops=dict(
                    arrowstyle="-", color=GRAY, lw=0.65, shrinkB=4, shrinkA=2, relpos=(0.05, 0)
                ),
            )
        else:
            for y, c in ((21, edge), (18, BLUE), (16, ORANGE)):
                label(a, 24.35, y, str(y), c, 7.95, align="left")
    handles = [
        Line2D([], [], lw=1.65, color=BLUE, label="Regular"),
        Line2D([], [], lw=1.35, color=ORANGE, ls=pattern, label="Irregular"),
        Patch(facecolor=band, edgecolor=edge, lw=0.75, label="Fine spacing, bounds"),
        Line2D(
            [],
            [],
            lw=1.05,
            color=GRAY,
            ls=(0, (1.1, 1.75)),
            label="Fixed strength or sufficient bit",
        ),
    ]
    f.fig.legend(
        handles=handles,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.002),
        borderaxespad=0,
        columnspacing=1.6,
        handletextpad=0.56,
        handlelength=2.5,
        fontsize=8.3,
    )
    f.save(dest / "growth.pdf", "The first split and the growth of the shared alphabet")


if __name__ == "__main__":
    render(Path(__file__).resolve().parent, Path.cwd())
