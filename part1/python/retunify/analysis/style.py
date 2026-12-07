"""Shared plotting style for all Retunify figures (light surface, validated palette)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C432 = "#2a78d6"   # slot 1 blue   -> 432 Hz
C440 = "#eb6834"   # slot 2 orange -> 440 Hz
C3   = "#1baf7a"   # slot 3 aqua   -> model / third series
GRAY = "#52514e"
GRID = "#e6e5e1"

def setup():
    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold",
        "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
        "text.color": "#0b0b0b", "legend.frameon": False, "savefig.dpi": 160,
        "savefig.bbox": "tight", "lines.linewidth": 2,
    })

import os
if os.environ.get("NO_TITLES"):
    # Journal mode: the legend carries the title, so suppress in-image titles.
    import matplotlib.axes, matplotlib.figure
    matplotlib.axes.Axes.set_title = lambda self, *a, **k: None
    matplotlib.figure.Figure.suptitle = lambda self, *a, **k: None
