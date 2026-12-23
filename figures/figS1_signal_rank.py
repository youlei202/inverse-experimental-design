import math
from pathlib import Path

import numpy as np
from style import Figure, label, INK, GRAY, FAINT, BLUE, ORANGE, GREEN

HERE = Path(__file__).resolve().parents[1]


def render(out):
    """Pattern support, the shared label, and the rank bound (section S3)."""
    f = Figure(360)
    f.panel("A", 2, 8)
    a = f.diagram(0, 0, 468, 169)
    # Order the doubletons to put the two merged columns next to each other.
    patterns = ["000", "100", "010", "001", "101", "011", "110", "111"]
    exclusive = np.array([0.85, 0.05, 0.05, 0.05, 0, 0, 0, 0])
    independent = np.array([0.05 ** p.count("1") * 0.95 ** p.count("0") for p in patterns])
    bits = np.array([list(map(int, p)) for p in patterns])
    assert np.allclose(independent @ bits, 0.05) and np.allclose(exclusive @ bits, 0.05)
    xx = np.arange(8) * 42 + 148
    label(a, 103, 30, "Light", size=8.7, align="right")
    for j in range(3):
        label(a, 119, 12 + j * 18, str(j + 1), size=8.7)
    for i, x in enumerate(xx):
        on = bits[i] == 1
        yy = 12 + 18 * np.arange(3)
        if on.sum() > 1:
            a.plot([x, x], [yy[on].min(), yy[on].max()], lw=1.15, color=INK)
        for y, active in zip(yy, on):
            a.plot(
                x,
                y,
                "o",
                ms=6.9,
                mec=INK if active else "#87919c",
                mew=0.8,
                mfc=INK if active else "white",
            )
    a.hlines((61, 110), 16, 465, color=FAINT, lw=0.65)
    for name, probs, y in (("Exclusive", exclusive, 75), ("Independent", independent, 124)):
        label(a, 16, y, name, size=8.35, align="left", bold=True)
        label(
            a, 16, y + 19, "4 labels" if name == "Exclusive" else "7 labels", size=8.3, align="left"
        )
        label(a, 123, y, "Prob. (%)", GRAY, 8.15, align="right")
        label(a, 123, y + 19, "Label", GRAY, 8.15, align="right")
        for i, (x, v) in enumerate(zip(xx, probs)):
            label(
                a,
                x,
                y,
                f"{100 * v:.4f}".rstrip("0").rstrip(".") if v else "–",
                INK if v else GRAY,
                8.3,
            )
            if v and i < 6:
                label(a, x, y + 19, str(i + 1), BLUE, 9.1, bold=True)
    mid = (xx[6] + xx[7]) / 2
    a.plot([xx[6], xx[6], mid - 7], [134, 143, 143], color=ORANGE, lw=0.9)
    a.plot([xx[7], xx[7], mid + 7], [134, 143, 143], color=ORANGE, lw=0.9)
    label(a, mid, 143, "7", ORANGE, 9.1, bold=True)
    label(a, mid, 157, "Shared label", ORANGE, 8.3)

    # The ordinate is logarithmic, but the ticks give numbers of labels.
    f.panel("B", 2, 178)
    a = f.axes(62, 187, 314, 135)
    ticks = range(0, 17, 2)
    a.set(
        xlim=(0.65, 16.4),
        ylim=(-0.2, 16.6),
        xticks=[1, 3, 5, 7, 9, 11, 13, 15, 16],
        yticks=ticks,
        yticklabels=[f"{2**y:,}" for y in ticks],
        xlabel="Number of plans, $K$",
        ylabel="Upper bound on labels",
    )
    a.annotate(
        "Three lights\n$K=d=3$\nAt most 8 labels",
        (3, 3),
        xytext=(3, 12.35),
        color=GRAY,
        size=8.45,
        va="center",
        ha="center",
        linespacing=1.35,
        arrowprops=dict(arrowstyle="-", lw=0.65, color=GRAY, shrinkA=4, shrinkB=4),
    )
    for d, c, marker, name in [
        (16, INK, "o", r"Full rank ($d=K$)"),
        (3, BLUE, "s", "$d=3$"),
        (2, ORANGE, "^", "$d=2$"),
        (1, GREEN, "D", "$d=1$"),
    ]:
        X = np.arange(1 if d == 16 else d, 17)
        Y = [math.log2(sum(math.comb(k, i) for i in range(min(k, d) + 1))) for k in X]
        a.plot(
            X,
            Y,
            marker=marker,
            mfc=c if d != 16 else "white",
            mec=c,
            mew=0.8,
            ms=3.35,
            color=c,
            lw=1.18,
            clip_on=False,
            markevery=[i for i, k in enumerate(X) if d == 16 or k > d],
        )
        label(a, 16.55, Y[-1], name, c, 8.55, align="left")
    f.save(out / "cost.pdf", "Overlap of light patterns and the rank bound")
