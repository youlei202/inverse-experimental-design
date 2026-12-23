from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle
from style import Figure, label, INK, GRAY, FAINT, BLUE, ORANGE

HERE = Path(__file__).resolve().parents[1]


def render(out):
    """The one- and two-reading experiments of section S2."""
    f = Figure(354)
    f.panel("A", 2, 8)
    p = np.array([0.80, 0.16, 0.04])
    q = np.array([0.10, 0.40, 0.50])
    size = 0.04
    one = np.array([0, 0, 1])
    two = np.array([0, 1, 1])
    assert np.isclose(p @ one, size) and np.isclose((p @ two) ** 2, size)
    power = [q @ one, (q @ two) ** 2]

    # The same three reading categories appear on both sides.
    a = f.axes(37, 22, 171, 106)
    for row, name, fc, ec, delta in [
        (p, "Background", "white", GRAY, -0.14),
        (q, "Signal", "#454f5d", "#454f5d", 0.14),
    ]:
        a.bar(np.arange(3) + delta, row * 100, width=0.237, fc=fc, ec=ec, lw=0.9, label=name)
        for i, v in enumerate(row):
            label(a, i + delta, 100 * v + 6, f"{100 * v:.0f}", size=8.4)
    a.set(
        xlim=(-0.48, 2.48),
        ylim=(0, 90),
        yticks=range(0, 81, 20),
        ylabel="Probability (%)",
        xticks=range(3),
        xticklabels=["Low", "Intermediate", "High"],
    )
    a.tick_params(axis="x", length=0, pad=5, labelsize=8.1)
    a.legend(
        loc="upper right",
        bbox_to_anchor=(1, 1.05),
        handlelength=1.2,
        handletextpad=0.6,
        labelspacing=0.56,
        borderaxespad=0,
    )

    # Each cell gives the recorded bit string. Its fill indicates rejection.
    a = f.diagram(219, 0, 249, 146)
    xx = [95, 140, 185]
    label(a, 140, 8, "First reading", size=9)
    for x, word in zip(xx, ("Low", "Intermediate", "High")):
        label(a, x, 25, word, size=7.95)
    label(a, 229, 25, "Power", size=8.2)
    for i, y in enumerate((44, 80, 102, 124)):
        if i == 0:
            label(a, 67, y, "Alone", align="right")
        else:
            label(a, 67, y, ("Low", "Intermediate", "High")[i - 1], align="right", size=8.1)
        for j, x in enumerate(xx):
            bits = str(one[j]) if i == 0 else str(two[j]) + str(two[i - 1])
            detect = "0" not in bits
            c = BLUE if not i else ORANGE
            a.add_patch(
                Rectangle(
                    (x - 21.9, y - 10.4), 43.8, 20.8, ec="none", fc=c if detect else "#edf0f2"
                )
            )
            label(a, x, y, bits, "white" if detect else GRAY, 9.3, bold=detect)
    label(a, 229, 44, f"{100 * power[0]:.0f}%", BLUE, 9, bold=True)
    label(a, 229, 102, f"{100 * power[1]:.0f}%", ORANGE, 9, bold=True)
    label(a, 6, 102, "Second reading", size=8.25, rotation=90)
    a.axhline(65, xmin=0.045, xmax=0.99, lw=0.5, color=FAINT)

    # Parameterize the common bit by its probability of flagging intermediate
    # readings. x and y are the resulting flag rates under the two hypotheses.
    f.panel("B", 2, 160)
    a = f.axes(37, 176, 417, 140)
    r = np.linspace(0, 1, 1001)
    x = p[2] + p[1] * r
    y = q[2] + q[1] * r
    loss1 = 100 * (power[0] - size * y / x)
    loss2 = 100 * (power[1] - y * y - (size - x * x) * y * (1 - y) / (x * (1 - x)))
    xstar = np.roots([9375, 4400, -535, -16]).real.max()
    rstar = 100 * (xstar - p[2]) / p[1]
    worst = 100 * (0.4 - 0.016 / xstar)
    assert abs(worst - 26.7425848764) < 1e-8
    a.set(
        xlim=(0, 100),
        ylim=(0, 40),
        xticks=np.arange(0, 101, 20),
        yticks=[0, 5, 10, 20, 30, 40],
        ylabel="Power loss (percentage points)",
        xlabel="Probability of flagging an intermediate reading (%)",
    )
    a.axhspan(0, 5, facecolor="#eef1f3", lw=0)
    a.axhline(5, color=GRAY, lw=0.7, ls=(0, (3, 2)))
    label(a, 50, 2.45, "Five-point tolerance", GRAY, 8.3)
    a.plot(100 * r, loss1, color=BLUE, lw=1.9)
    a.plot(100 * r, loss2, color=ORANGE, lw=1.9, ls=(0, (4, 1.4)))
    for n, val, col, mark in [(0, loss1[0], BLUE, "o"), (100, loss2[-1], ORANGE, "s")]:
        a.plot(n, val, mark, ms=5, color=col, clip_on=False, zorder=5)
    label(a, 21, 10.6, "One reading", BLUE, 9, bold=True)
    label(a, 72.5, 10.0, "Two readings", ORANGE, 9, bold=True)
    a.vlines(rstar, 5, worst, color=GRAY, ls=(0, (2.5, 2.5)), lw=0.67)
    a.plot(rstar, worst, "o", ms=6.4, mfc=INK, mec="white", mew=0.8, zorder=5)
    a.vlines(rstar, worst + 1.4, 31.7, lw=0.6, color=INK)
    label(a, rstar, 37.85, "Minimum worst loss", size=8.6)
    label(a, rstar, 34.0, f"{worst:.2f} points at {rstar:.2f}%", size=8.75, bold=True)
    f.save(out / "conflict.pdf", "One bit for one or two observations")
