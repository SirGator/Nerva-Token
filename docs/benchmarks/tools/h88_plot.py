"""Render paired H88 learning curves from the validated greedy continuations."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from h88_report import BLOCKS, INPUTS, FILLERS, curve, read

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#162e46", "#50657b", "#dce4ec"
STYLE = {
    "Random": ("Zufällig", "#304963", "o", "-"),
    "Curriculum": ("Kurz zuerst", "#ac5723", "s", "--"),
    "Interleaved": ("Abwechselnd", "#007667", "D", "-"),
    "Reverse": ("Lang zuerst", "#7954aa", "^", ":"),
}


def main():
    cells = read(ROOT / "h88.tsv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "font.size": 12})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.1))
    fig.subplots_adjust(left=.065, right=.97, top=.7, bottom=.185, wspace=.2)
    fig.text(.028, .91, "Wie die Reihenfolge der Trainingsbeispiele wirkt", weight="bold", size=20)
    fig.text(.97, .92, "H88    /    Fast · 128 Neuronen", ha="right", weight="bold", color="#007667")
    fig.text(.029, .854, "Alle sieben Tokens richtig (%)   ·   Fehlendes Paar   ·   144 Fälle je Initialisierung   ·   Mittel über zehn Initialisierungen", color=MUTED)
    for ax, filler, label in zip(axes, FILLERS, ("Ausgeglichene Häufigkeiten", "Ziehen mit Zurücklegen")):
        ax.set_title(label, fontsize=14, fontweight="bold", loc="left", pad=14)
        ax.spines[:].set_visible(False)
        ax.yaxis.grid(color=GRID, linewidth=.9)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors=MUTED)
        ax.set_xticks(BLOCKS, [f"{i*INPUTS:,}".replace(",", " ") for i in BLOCKS])
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        for arm, (name, color, marker, style) in STYLE.items():
            ax.plot(BLOCKS, curve(cells, arm, filler), label=name, color=color, marker=marker,
                    linewidth=2.4, linestyle=style, markersize=6.5, markeredgecolor="white", markeredgewidth=.6)
        ax.margins(x=.055, y=.1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .797),
               ncol=4, frameon=False, handlelength=2.8)
    fig.text(.5, .064, "Eingabetokens für Netzupdates je Modell   ·   Je Messung zusätzlich 4.475 Tokens für die Auslese",
             ha="center", color=MUTED)
    fig.savefig(ROOT / "h88.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
