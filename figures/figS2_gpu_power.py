import json
from pathlib import Path
import statistics

import numpy as np
from style import Figure, label, INK, GRAY, FAINT, BLUE, ORANGE, GREEN

HERE = Path(__file__).resolve().parents[1]


def _stack(x, pitch):
    """Separate points vertically without moving the measured x coordinates.

    x and pitch are in printed points. Use a triangular packing where possible
    and a stable sort to make coincident readings deterministic.
    """
    y = np.zeros(len(x))
    order = np.argsort(x, kind="stable")
    start = 0
    for i, index in enumerate(order):
        while x[index] - x[order[start]] >= pitch:
            start += 1
        other = order[start:i]
        if len(other):
            dx = x[index] - x[other]
            dy = np.sqrt(pitch**2 - dx**2)
            options = np.r_[0, y[other] - dy, y[other] + dy]
            valid = np.all(abs(options[:, None] - y[other]) >= dy - 1.0e-9, axis=1)
            y[index] = min(options[valid], key=abs)
    return y


def render(out):
    """Report the empirical laws and their power curves, separately calibrated."""
    results = json.loads((HERE / "results/gpu_power/results.json").read_text())
    cuts = [160, 275, 300, 330, 365, 405, 565]
    f = Figure(375)
    f.panel("A", 2, 8)
    width, height = 375, 140
    a = f.axes(82, 36, width, height)
    a.set(xlim=(125, 600), ylim=(height, 0), yticks=[], xticks=cuts, xlabel="Board power (W)")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="x", labelsize=8.05)
    for cut in cuts:
        strong = cut in (275, 405)
        a.axvline(
            cut,
            lw=0.85 if strong else 0.48,
            color=INK if strong else FAINT,
            ls=(0, (3, 2)) if strong else "-",
            zorder=0,
        )
    for tick in a.get_xticklabels():
        if tick.get_text() in ("275", "405"):
            tick.set_weight("bold")
    a.axhline(65, xmin=-0.196, xmax=1, lw=0.5, color=FAINT, clip_on=False, zorder=-1)
    f.text(76, 25, "Input bin", align="right")
    for i, (l, r) in enumerate(zip([125] + cuts, cuts + [600])):
        label(a, (l + r) / 2, -11, str(i), size=8.55, clip_on=False)
    for j, key in enumerate(("same", "transfer")):
        rows = [
            json.loads(line)
            for line in (HERE / f"data/gpu_power/{key}/audit.jsonl").read_text().splitlines()
        ]
        pooled = results[key]["pooled"]
        assert len(rows) == 700
        power = np.array([statistics.median(p for _, p in row["polls"]) / 1000 for row in rows])
        role = np.array([row["role"] for row in rows])
        mode = np.array([row["mode"] for row in rows])
        bins = np.searchsorted(cuts, power, side="right")
        counts = np.array(
            [np.bincount(bins[role == r], minlength=8) for r in ("control", "light", "heavy")]
        )
        assert counts.tolist() == pooled["counts"]
        assert counts[0, 1] == counts[0, 6] == 20
        assert counts[1, 1] == counts[2, 6] == 100
        assert (bins[mode == "L"] == 1).all() and (bins[mode == "H"] == 6).all()
        assert np.isin(bins[mode == "M"], [2, 3, 4, 5]).all()
        loc = j * 70
        label(a, 24.5, loc + 29, "Card " + "AB"[j], bold=True, align="left")
        for is_control, y, group in [(False, loc + 12, "Targets"), (True, loc + 42, "Controls")]:
            label(a, 118, y, group, align="right")
            for load, color in zip("LMH", (BLUE, "#4b5560", ORANGE)):
                x = power[(mode == load) & ((role == "control") == is_control)]
                if not x.size:
                    continue
                pitch = 1.04 if load == "M" else 1.16
                dy = _stack(x * width / 475, pitch)
                assert abs(dy).max() < (21 if is_control else 12)
                a.scatter(x, y + dy, color=color, s=(0.875 * pitch) ** 2, lw=0, zorder=3)
                # The counts distinguish background extremes from targets.
                right = x.max() + 6
                label(a, right, y, f"{len(x)}", color, 8.25, align="left")
        if not j:
            for x, name, c in [
                (224, "Light", BLUE),
                (344, "Routine", GRAY),
                (485, "Heavy", ORANGE),
            ]:
                label(a, x, -28, name, c, size=8.6, bold=True)
        # The same extreme bins carry 4% each under the mixed background.
        assert counts[0].sum() == 500
        p = counts[0, 1] / counts[0].sum()
        assert np.isclose(1 - pooled["lower"], 0.05 / (2 * p))
        assert all(
            np.isclose(v["power"], 0.55) and np.isclose(v["size"], 0.044) for v in pooled["flag"]
        )
        assert all(
            np.isclose(v["power"], 1) and np.isclose(v["size"], p)
            for rule in ("switch", "joint")
            for v in pooled[rule]
        )
        steady = np.array(results[key]["steady"]["counts"])
        assert steady[0].sum() == 460 and not steady[0, [1, 6]].any()
        assert (counts[1:] == steady[1:]).all()
    # In the empirical mixed controls the target bins have equal mass p.
    # A shared flag pools 2p. The equal-mixture bound in section S5 is tight.
    f.panel("B", 2, 220)
    a = f.axes(42, 235, 405, 104)
    x = np.arange(0, 8.001, 0.01)
    shared = "#303946"
    a.set(
        xlim=(0, 8.1),
        ylim=(0, 108),
        xticks=np.arange(9),
        yticks=[0, 20, 40, 60, 80, 100],
        xlabel="False alarm limit (%)",
        ylabel="Detection probability (%)",
    )
    a.fill_between([0, 5], 90, 100, color="#e2ece9", lw=0, zorder=-2)
    a.axhline(90, lw=0.72, color=GRAY, ls=(0, (2.5, 2.5)), zorder=-1)
    a.axvline(5, lw=0.72, color=GRAY, ls=(0, (2.5, 2.5)), zorder=-1)
    a.plot([0, 4], [100, 100], ls=(0, (2.3, 1.7)), color=GRAY, lw=1.15)
    a.plot(x, np.minimum(100, x / p), color=GREEN, lw=1.7)
    a.plot(x, np.minimum(100, x / (2 * p)), color=shared, lw=1.7, ls=(0, (5, 1.5)))
    label(a, 0.12, 114, "Common bit, routine controls", GRAY, size=8.5, align="left")
    label(a, 4.03, 114, "Three labels or dedicated bit, mixed controls", GREEN, 8.25, align="left")
    label(a, 6.86, 63, "Common bit\nmixed controls", shared, 8.55)
    label(a, 0.16, 82.3, "90% target", GRAY, 8.1, align="left")
    label(a, 5.16, 7.5, "5% limit", GRAY, 8.1, align="left")
    for ux, uy, marker, c in [
        (0, 100, "s", INK),
        (4, 100, "^", GREEN),
        (4.4, 55, "o", shared),
        (5, 62.5, "o", shared),
    ]:
        a.plot(ux, uy, marker, ms=5.8, mfc=c, mec="white", mew=0.65, zorder=5, clip_on=False)
    for ux, uy, txt, dx, dy, align in [
        (4.4, 55, "4.4%, 55%", -10, -24, "right"),
        (5, 62.5, "5%, 62.5%", 8, -15, "left"),
    ]:
        a.annotate(
            txt,
            (ux, uy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=align,
            va="center",
            size=8.45,
            color=INK,
            arrowprops=dict(arrowstyle="-", lw=0.65, color=INK, shrinkB=4),
        )
    f.save(out / "gpu.pdf", "Board power and detectability of light and heavy loads")
