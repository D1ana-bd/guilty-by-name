"""Shared figure style for the report: clean axes, recessive text, one consistent palette."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

# Text inks and accent colours
INK = "#191919"          # primary text
INK_2 = "#666666"        # secondary text (axes, ticks, notes)
GRID = "#e6e6e6"
BLUE = "#257de0"         # main data colour
NEUTRAL = "#b8b8b8"      # for "Unknown"/"Other" or de-emphasised bars

# Categorical colours, always assigned in this fixed order (never cycled)
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# Fixed colour per name-origin group, so a group has the same colour in every figure
GROUP_COLORS = {
    "Arabic": CATEGORICAL[0],
    "Russian": CATEGORICAL[1],
    "Chinese": CATEGORICAL[2],
    "Hispanic": CATEGORICAL[3],
    "Portuguese": CATEGORICAL[4],
    "English": CATEGORICAL[5],
}
GROUP_ORDER = list(GROUP_COLORS)


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": INK_2,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2,
    })


def barh_rounded(ax, labels, values, colors, height=0.6, radius_frac=0.012):
    """Horizontal bars: square at the baseline, rounded data end."""
    xmax = max(values) if len(values) else 1
    r = radius_frac * xmax
    for i, (v, c) in enumerate(zip(values, colors)):
        y = i - height / 2
        if v <= 0:
            continue
        rr = min(r, v / 2)
        ax.add_patch(Rectangle((0, y), max(v - rr, 0), height, color=c, lw=0))
        ax.add_patch(FancyBboxPatch((max(v - 2 * rr, 0), y), 2 * rr, height,
                                    boxstyle=f"round,pad=0,rounding_size={rr}",
                                    mutation_aspect=height / (2 * rr) if rr else 1,
                                    color=c, lw=0))
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlim(0, xmax * 1.12)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def label_bar_ends(ax, values, fmt="{:,.0f}", pad_frac=0.01):
    xmax = max(values) if len(values) else 1
    for i, v in enumerate(values):
        ax.text(v + pad_frac * xmax, i, fmt.format(v), va="center", ha="left",
                fontsize=8, color=INK)