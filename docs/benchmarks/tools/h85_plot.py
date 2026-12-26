"""Reproduce the H85 main and transfer comparisons at 64 intervening tokens."""

from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import h85_report as main_run
import h85_transfer as transfer

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED = "#20334c", "#405875"
COLORS = {"Fast": "#00655d", "End": "#365e94"}
ARMS = ("Fast", "End", "Static", "Erase", "Blank")
FITS = ("Full", "Holdout")


def rates():
    path = ROOT / "h85.tsv"
    groups = main_run.read(path)
    rows = transfer.read(ROOT / "h85-transfer.tsv", path)
    cases = list(product(main_run.SEEDS, transfer.STORIES, main_run.TARGETS))

    primary, secondary = {}, {}
    for arm in ARMS:
        hits = sum(groups[s, arm, 64, i][c] == main_run.TARGETS[c] for s, i, c in cases)
        primary[arm] = 100 * hits / len(cases)
    for fit, filler, arm in product(FITS, transfer.FILLERS, COLORS):
        hits = sum(rows[s, arm, filler, fit, i, c] == main_run.TARGETS[c] for s, i, c in cases)
        secondary[fit, filler, arm] = 100 * hits / len(cases)
    return primary, secondary


def bars(ax, y, values, height, colors):
    ax.set_xlim(0, 100)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e1e7ed")
    ax.barh(y, values, height=height, color=colors)
    for row, value in zip(y, values):
        inside = value >= 50
        ax.annotate(f"{value:.2f}".replace(".", ","), (value, row),
                    xytext=(-5 if inside else 5, 0), textcoords="offset points",
                    va="center", ha="right" if inside else "left", weight="bold",
                    color="white" if inside else INK)


def main():
    primary, secondary = rates()
    plt.rcParams.update({"text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.edgecolor": "#c5d0dc", "font.size": 11.5})
    fig = plt.figure(figsize=(13.2, 5.75))
    fig.text(.017, .914, "Alle sieben Tokens richtig (%)", weight="bold", fontsize=16)
    fig.text(.98, .918, "64 Zwischentokens · 10 Netze · je 1.440 Fortsetzungen",
             ha="right", color=MUTED, fontsize=12)
    fig.text(.017, .795, "Hauptversuch", weight="bold", fontsize=14)
    fig.text(.465, .795, "Transfer", weight="bold", fontsize=14)
    fig.legend(handles=[Patch(color=c, label=arm) for arm, c in COLORS.items()],
               loc="center right", bbox_to_anchor=(.99, .814), frameon=False,
               ncols=2, handlelength=1.2, handletextpad=.45, columnspacing=1.4)

    left = fig.add_axes([.09, .27, .322, .46])
    left.set(ylim=(4.5, -.5), xticks=range(0, 101, 20))
    left.set_yticks(range(5), ARMS, weight="bold")
    bars(left, range(5), list(primary.values()), .64,
         [COLORS.get(arm, "#91a4ba") for arm in ARMS])

    for fit, start in zip(FITS, (.59, .803)):
        ax = fig.add_axes([start, .27, .173, .402])
        ax.set(ylim=(1.5, -.5), xticks=[0, 50, 100])
        ax.set_title(fit, weight="bold", color=INK, fontsize=12.5, pad=8)
        ax.set_yticks([0, 1], transfer.FILLERS, weight="bold")
        ax.tick_params(labelleft=fit == "Full")
        ax.axhline(.5, color="#e1e7ed", lw=1.1)
        values = [secondary[fit, f, a] for f, a in product(transfer.FILLERS, COLORS)]
        bars(ax, [-.18, .18, .82, 1.18], values, .304, list(COLORS.values()) * 2)

    fig.text(.017, .116, "Bei Full kommen alle sechs Kombinationen aus Tier und Jahreszeit im Training vor. "
             "Bei Holdout fehlt die jeweils getestete Kombination.", color=MUTED)
    fig.text(.017, .047, "Balanced verwendet jeden der acht Zwischensätze zweimal. "
             "Drawn zieht 16 Sätze mit Zurücklegen. Der Hauptversuch entspricht Full mit Balanced.", color=MUTED)
    fig.savefig(ROOT / "h85.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
