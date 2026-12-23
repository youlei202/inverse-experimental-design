"""Common typography and coordinates. Figure dimensions are in PDF points."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Use Matplotlib's bundled fonts so the plots need no system fonts or TeX.
INK = "#191d24"
GRAY = "#505b66"
FAINT = "#c8ced3"
BLUE = "#1263a0"
ORANGE = "#be451a"
GREEN = "#00796b"
GOLD = "#f4b948"
WIDTH = 468  # 6.5 in, the width of the typeset figures

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.6,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "axes.linewidth": 0.55,
        "axes.labelpad": 4,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 8.4,
        "pdf.fonttype": 42,
        "pdf.compression": 9,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def label(ax, x, y, text, color=INK, size=8.6, align="center", bold=False, **kw):
    return ax.text(
        x,
        y,
        text,
        color=color,
        fontsize=size,
        ha=align,
        va="center",
        weight="bold" if bold else "regular",
        linespacing=1.18,
        **kw,
    )


class Figure:
    """Place axes and labels relative to the upper left corner."""

    def __init__(self, height):
        self.height = height
        self.fig = plt.figure(figsize=(WIDTH / 72, height / 72))

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / WIDTH, 1 - (y + h) / self.height, w / WIDTH, h / self.height])

    def diagram(self, x, y, w, h):
        ax = self.axes(x, y, w, h)
        ax.set(xlim=(0, w), ylim=(h, 0))
        ax.set_axis_off()
        return ax

    def text(self, x, y, text, color=INK, size=8.6, align="left", bold=False, **kw):
        return self.fig.text(
            x / WIDTH,
            1 - y / self.height,
            text,
            color=color,
            ha=align,
            va="center",
            fontsize=size,
            linespacing=1.16,
            weight="bold" if bold else "regular",
            **kw,
        )

    def panel(self, letter, x, y):
        return self.text(x, y, letter, size=12, bold=True)

    def line(self, x0, y0, x1, y1, **kw):
        self.fig.add_artist(
            Line2D(
                [x0 / WIDTH, x1 / WIDTH],
                [1 - y0 / self.height, 1 - y1 / self.height],
                transform=self.fig.transFigure,
                **kw,
            )
        )

    def save(self, path, title):
        self.fig.savefig(path, metadata={"Title": title, "CreationDate": None, "ModDate": None})
        self.fig.savefig(path.with_suffix(".png"), dpi=216)
        plt.close(self.fig)
