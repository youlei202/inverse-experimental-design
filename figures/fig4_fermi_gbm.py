import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle
from style import Figure, label, INK, GRAY, BLUE, ORANGE, GREEN, GOLD

HERE = Path(__file__).resolve().parents[1]


def read_csv(relative_path):
    with (HERE / relative_path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def render(out):
    """The January design backgrounds, common label map and reference test."""
    jan = read_csv("results/fermi_gbm/robust/results/scores.csv")
    days = sorted({v["day"] for v in jan})
    assert days == [f"{yr}-01-{d:02d}" for yr in (2025, 2026) for d in range(1, 29)]
    scores = {(r["model"], r["day"], int(r["keV"])): r for r in jan}
    profiles = json.loads((HERE / "data/fermi_gbm/fermi/frozen.json").read_text())["source"][
        "profiles"
    ]
    mapping = read_csv("results/fermi_gbm/robust/results/mapping.csv")
    codes = {int(r["channel"]): int(r["label4"]) for r in mapping}
    assert sorted(codes) == list(range(128))
    assert {k for k in codes if codes[k] == 3} == {30, 35, 36, 45, 46}
    assert {k for k in codes if codes[k] == 2} == set(range(47, 54))
    assert {k for k in codes if codes[k] == 1} == set(range(31, 35))
    assert list(codes.values()).count(0) == 112

    def status(m, d):
        pair = [scores[m, d, en] for en in (50, 100)]
        alarm = max(float(r["fa"]) for r in pair) > 0.05
        loss = max(float(r["loss"]) for r in pair) > 0.05
        assert min(float(r["power"]) for r in pair) >= 0.30
        assert not (alarm and loss)
        assert all(r["passes"] == "True" for r in pair) == (not (alarm or loss))
        return 2 if alarm else 1 if loss else 0

    f = Figure(375)
    left, jump, w = 115, 160, 148
    years = (2025, 2026)
    key_days = (18, 20)
    colors = (BLUE, GREEN)
    day = np.arange(1, 29)

    def calendar(ax, j):
        ax.set(xlim=(0.5, 28.5), xticks=(1, 7, 14, 18, 25, 28) if not j else (1, 7, 14, 20, 28))
        ax.tick_params(axis="x", labelsize=7.95, length=2.5)
        k = key_days[j]
        ax.axvspan(k - 0.5, k + 0.5, facecolor="#e8e7e1", lw=0, zorder=-1)
        for t in ax.get_xticklabels():
            if t.get_text() == str(k):
                t.set_weight("bold")

    f.panel("A", 2, 8)
    titles = [(24, "Labels"), (72, "Test"), (431, "Days")]
    for x, name in titles:
        f.text(x, 24, name, size=8.35, bold=True)
    models = [
        ("old_frozen", "3 (2024)", "Fixed", 51),
        ("old_retuned", "3 (2024)", "Local", 54),
        ("three_retuned", "3 (new)", "Local", 55),
        ("four_calibrated", "4 (new)", "Local", 56),
    ]
    row_labels = []
    for i, (m, readout, test, correct) in enumerate(models):
        states = np.array([status(m, d) for d in days])
        assert (states == 0).sum() == correct
        row_labels.append(states)
        y = 37 + 12 * i
        f.text(24, y, readout, size=8.25)
        f.text(72, y, test, size=8.25)
        f.text(431, y, f"{correct}/56", size=8.45)
    symbols = [
        ("o", "#828d98", 2.85, 0, "Both energies pass"),
        ("x", ORANGE, 3.8, 1.1, "Loss >5 points"),
        ("^", INK, 4.2, 0, "False alarms >5%"),
    ]
    for x, (mark, color, size, lw, name) in zip((117, 244, 346), symbols):
        f.line(x, 7, x, 7, marker=mark, ms=size + 1, markeredgewidth=lw, ls="none", color=color)
        f.text(x + 7, 7, name, size=8.35)
    for j, year in enumerate(years):
        start = left + j * jump
        f.text(start + w / 2, 24, f"January {year}", size=8.55, align="center", bold=True)
        a = f.axes(start, 31, w, 48)
        calendar(a, j)
        a.set(ylim=(3.5, -0.5), yticks=[])
        a.spines["left"].set_visible(False)
        for i, states in enumerate(row_labels):
            for s, (mark, color, size, lw, _) in enumerate(symbols):
                subset = day[states[28 * j : 28 * (j + 1)] == s]
                a.plot(
                    subset,
                    np.full(len(subset), i),
                    ls="none",
                    marker=mark,
                    color=color,
                    ms=size,
                    mew=lw,
                )
    f.text(105, 88, "Day", align="right", size=8.1)

    # Incident energy and recorded channel are different quantities. Show
    # each response as probability per channel, normalized over all 128.
    f.panel("B", 2, 110)
    a = f.axes(56, 114, 403, 72)
    a.set(
        xlim=(27.5, 55.5), ylim=(0, 21), yticks=[0, 5, 10, 15, 20], ylabel="Response (%)", xticks=[]
    )
    for i, (profile, c) in enumerate(zip(profiles, colors)):
        p = np.array(profile["probabilities"])
        assert len(p) == 128 and np.isclose(p.sum(), 1)
        en = profile["source_keV"]
        assert en == (50, 100)[i]
        edges = np.arange(27.5, 56.5)
        a.stairs(100 * p[28:56], edges, color=c, fill=True, lw=0, alpha=0.12)
        a.stairs(100 * p[28:56], edges, color=c, lw=1.5, ls="-" if not i else (0, (4, 1.4)))
        label(
            a,
            (35.1, 46.9)[i],
            17.7,
            f"{en} keV",
            c,
            8.7,
            align="left" if not i else "right",
            bold=True,
        )
    for i in range(28, 56):
        code = codes[i]
        a.add_patch(
            Rectangle(
                (i - 0.47, -4.78),
                0.94,
                3.92,
                fc=("#e6eaed", BLUE, GREEN, GOLD)[code],
                ec="none",
                clip_on=False,
            )
        )
        label(a, i, -2.85, str(code), INK if code in (0, 3) else "white", size=8.1)
        if i % 2 == 0:
            label(a, i, -7.3, str(i), size=7.95)
    label(a, 27.1, -2.85, "Label", align="right", size=8.2)
    label(a, 27.1, -7.3, "Channel", align="right", size=8.2)
    a.add_patch(Rectangle((38.15, 9.5), 0.94, 3.92, fc=GOLD, ec="none"))
    label(a, 38.62, 11.46, "3", size=8.1)
    label(a, 39.4, 11.46, "Shared edges", align="left")

    f.panel("C", 2, 231)
    f.text(17, 303, "Power loss (percentage points)", rotation=90, align="center", size=8.35)
    for j, year in enumerate(years):
        f.text(
            left + j * jump + w / 2, 237, f"January {year}", align="center", size=8.55, bold=True
        )
    for i, (en, c, marker) in enumerate(zip((50, 100), colors, ("o", "D"))):
        losses = np.array([100 * float(scores["rank499", d, en]["loss"]) for d in days])
        assert all(status("rank499", d) == 0 for d in days)
        f.text(84, 271 + 58 * i, f"{en} keV", c, 8.85, align="right", bold=True)
        for j in range(2):
            a = f.axes(left + j * jump, 249 + 58 * i, w, 49)
            calendar(a, j)
            a.set(ylim=(0, 5.25), yticks=[0, 2.5, 5], yticklabels=["0", "2.5", "5"])
            a.tick_params(axis="y", labelleft=not j, left=not j, labelsize=7.95)
            a.tick_params(axis="x", labelbottom=bool(i), bottom=bool(i))
            a.spines["left"].set_visible(not j)
            a.axhline(5, color=GRAY, lw=0.7, ls=(0, (3, 2)))
            a.plot(
                day,
                losses[28 * j : 28 * (j + 1)],
                ls="none",
                marker=marker,
                ms=3.45 if not i else 3.15,
                mew=0,
                color=c,
            )
            if i == 1 and not j:
                peak = np.argmax(losses)
                assert peak == 17 and abs(losses[peak] - 3.8031) < 0.0001
                a.annotate(
                    f"{losses[peak]:.2f}",
                    (peak + 1, losses[peak]),
                    xytext=(12, 3),
                    textcoords="offset points",
                    color=c,
                    size=8.1,
                    ha="left",
                    va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.62, color=c),
                )
            if j:
                label(a, 29.6, 5, "Limit", GRAY, 8.1, align="left")
    f.text(105, 366, "Day", align="right", size=8.1)
    f.save(out / "gbm.pdf", "Readout coverage and energy response in Fermi GBM")
