"""Plot settings shared by the supplementary figures. No plotting dependency in the evaluator."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#172F46"
MUTED = "#49647A"
GRID = "#D8E2E9"
PURPLE = "#6B4E9D"
TEAL = "#006D6A"
ORANGE = "#B3481D"
BLUE = "#185896"
COLORS = (TEAL, ORANGE, PURPLE, BLUE)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color":INK, "axes.labelcolor":MUTED,
    "xtick.color": MUTED, "ytick.color":MUTED, "axes.titleweight":"bold", "axes.titlecolor": INK,
    "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
    "axes.spines.bottom":False, "axes.axisbelow": True, "xtick.major.size":0, "ytick.major.size":0,
    "svg.hashsalt":"paired-recovery", "svg.fonttype":"none", "savefig.facecolor":"white",
})


def save(fig, path):
    path = Path(path)
    fig.savefig(path, dpi=120, metadata={"Date":None} if path.suffix==".svg" else {})
    plt.close(fig)
    if path.suffix==".svg":
        rows = path.read_text(encoding="utf-8").splitlines()
        path.write_text("".join(line.rstrip()+"\n" for line in rows), encoding="utf-8")


def header(fig, title, caption, *, y=.96):
    fig.text(.055, y, title, va="top", fontsize=18, weight="bold")
    fig.text(.055, y-.053, caption, va="top", fontsize=11, color=MUTED)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=.8)
    ax.tick_params(pad=6)
