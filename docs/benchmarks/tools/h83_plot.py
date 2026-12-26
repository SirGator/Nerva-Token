"""Reproduce the H83 recall and paired modulation figure from archived counts."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

import h83_report as report

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, TEAL = "#20334c", "#405875", "#00564e"
FILLERS = {"Immediate": "Sofort", "Mixed": "Gemischt", "Periodic": "Periodisch"}
TIMING = {"Regular": "regelmäßig", "Varied": "wechselnd"}


def number(value):
    return f"{value:.2f}".replace(".", ",")


def recall(ax, rows):
    ax.set(xlim=(0, 6.6), ylim=(4.1, -1.32))
    ax.set_axis_off()
    colors = LinearSegmentedColormap.from_list("accuracy", ["#edf6f6", "#99d1c6", TEAL])
    norm = Normalize(50, 75)
    modes = ("Fast", "Predict", "Mirror", "Predict")
    for middle, width, title in ((3.97, 2.92, "Eigener Lesekopf"), (6.05, 1, "Fast-Kopf")):
        ax.text(middle, -1, title, ha="center", color=TEAL, weight="bold")
        ax.hlines(-.81, middle - width/2, middle + width/2, color="#93bcb9", lw=1.5)
    centers = (3, 3.97, 4.94, 6.05)
    for x, name in zip(centers, modes):
        ax.text(x, -.31, name, ha="center", weight="bold")
    for x, label in ((0, "Füllfolge"), (1.22, "Abstände")):
        ax.text(x, -.31, label, weight="bold")
    for i, case in enumerate(report.CONDITIONS):
        kind, time = case
        y = i + (.46 if i < 2 else .54)
        ax.text(0, y, FILLERS[kind], va="center")
        ax.text(1.22, y, TIMING[time], va="center", color=MUTED)
        for j, (x, mode) in enumerate(zip(centers, modes)):
            cell = report.totals(rows, mode, case)
            rate = 100 * cell["all" if j < 3 else "frozen_all"] / cell["trials"]
            ax.add_patch(Rectangle((x - .47, y - .48), .94, .96,
                                   facecolor=colors(norm(rate))))
            ax.text(x, y, number(rate), ha="center", va="center", weight="bold",
                    fontsize=12.5, color="white" if rate >= 69 else "#10233a")


def probe(ax, rows):
    ax.set(xlim=(40, 62), ylim=(2.49, -.49), xticks=range(40, 61, 5))
    ax.set_axisbelow(True)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", color="#e1e7ed")
    ax.axvline(50, ls="--", color=MUTED, lw=1.2)
    labels = []
    for i, kind in enumerate(report.KINDS):
        group = [rows[s, kind] for s in report.SEEDS]
        n = sum(r["pairs"] - r["missing"] for r in group)
        rate = 50 * sum(r["rank2"] for r in group) / n
        label = FILLERS[kind] if kind == "Immediate" else "64 " + FILLERS[kind].lower()
        labels.append(f"{label}\n(n = {n})")
        ax.hlines(i, 50, rate, color="#ca8151", lw=3)
        ax.plot(rate, i, "o", ms=9, color="#a44c21")
        ax.text(rate + .9, i, number(rate), va="center", weight="bold")
    ax.set_yticks(range(3), labels)


def main():
    rows = report.read(ROOT / "h83.tsv")
    paired = report.read_probe(ROOT / "h83-probe.tsv")
    plt.rcParams.update({"text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.edgecolor": "#c5d0dc", "font.size": 11.5})
    fig = plt.figure(figsize=(13.2, 5.15))
    fig.text(.017, .914, "Vier von vier Antworten richtig (%)", weight="bold", fontsize=14)
    fig.text(.017, .842, "64 Fülltokens · 10 Graphen · je 1.200 Fälle", color=MUTED)
    fig.text(.629, .914, "Rangquote des Schreibfaktors (%)", weight="bold", fontsize=14)
    fig.text(.629, .842, "Unveränderter Fast-Verlauf · regelmäßige Eingabe", color=MUTED)
    recall(fig.add_axes([.017, .13, .573, .633]), rows)
    probe(fig.add_axes([.74, .235, .24, .486]), paired)
    fig.text(.017, .047, "Der Fast-Kopf bleibt beim Wechsel zu Predict unverändert.", color=MUTED)
    fig.text(.629, .047, "Korrektur > Bestätigung · Gleichstand zählt halb", color=MUTED)
    fig.savefig(ROOT / "h83.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
