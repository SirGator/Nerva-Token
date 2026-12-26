"""Reproduce the paired H86 comparison for Balanced, Reweighted, 64 tokens."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import h86_joint
import h86_report
from h85_report import SEEDS, TARGETS
from h85_transfer import STORIES

ROOT = Path(__file__).resolve().parents[1]
N = len(STORIES) * len(TARGETS)
INK, MUTED, GRID = "#162e46", "#50657b", "#dce4ec"
BLUE, TEAL, PALE = "#4d79ac", "#007667", "#edf8f5"
LABELS = (
    ("Referenz · Fast", "128 Neuronen · 48 Geschichten"),
    ("A   Mehr Trainingsdaten", "128 Neuronen · 144 Geschichten"),
    ("B   Größeres Netz", "256 Neuronen · 48 Geschichten"),
    ("C   Beide Änderungen", "256 Neuronen · 144 Geschichten"),
    ("D   Gemeinsames Training", "Referenz mit 3 Lernschritten"),
    ("E   Prognose beim Schreiben", "Referenz mit Predict"),
)


def counts():
    grid = h86_report.read(ROOT / "h86.tsv")
    joint, _ = h86_joint.read(ROOT / "h86-joint.tsv")
    rows = []
    for seed in SEEDS:
        base = grid[seed, 128, 48, "Fast", "Balanced", "Reweighted"].exact
        delta = h86_report.contrasts(grid, seed, "Balanced", "Reweighted")
        before, after = (joint[seed, "Balanced", "held", step] for step in (0, 3))
        if before["exact"] != base or before["n"] != N or after["n"] != N:
            raise ValueError(f"unpaired joint training results for seed {seed}")
        rows.append((base, base + delta["A_data"], base + delta["B_size"],
                     base + delta["C_both"], after["exact"], base + delta["Predict-Fast"]))
    return list(zip(*rows))


def mean(values, signed=False):
    percent = 100 * sum(values) / (N * len(values))
    text = f"{percent:+.2f}" if signed else f"{percent:.2f} %"
    return text.replace(".", ",").replace("-", "−")


def dots(ax, row, values, paired=False):
    # Keep the exact horizontal coordinate. Stack overlapping seeds vertically.
    step = 6.3
    scale = ax.get_window_extent().width * 72 / ax.figure.dpi / (ax.get_xlim()[1] - ax.get_xlim()[0])
    placed = []
    for count in sorted(values):
        x = 100 * count / N
        offsets = (step * i for i in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5))
        y = next(d for d in offsets if all(
            abs(d - dy) >= step - .01 or abs(x - dx) * scale >= step for dx, dy in placed))
        placed.append((x, y))
    center = (max(y for _, y in placed) + min(y for _, y in placed)) / 2
    for x, y in placed:
        color = TEAL if paired and x >= 5 else BLUE
        ax.annotate("●", (x, row), xytext=(0, y - center), textcoords="offset points",
                    ha="center", va="center", fontsize=7.1, color=color)


def panel(fig, left, width, limits, ticks, title):
    ax = fig.add_axes([left, .212, width, .545])
    ax.set(xlim=limits, ylim=(5.5, -.5), xticks=ticks, yticks=[])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=10.5)
    ax.xaxis.grid(True, color=GRID, lw=.8)
    fig.text(left, .795, title, size=12, weight="bold", color=INK)
    return ax


def main():
    results = counts()
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig = plt.figure(figsize=(15, 7.4), facecolor="white")
    fig.text(.025, .916, "Transfer auf unbekannte Tier-Jahreszeit-Paare", size=22, weight="bold")
    fig.text(.976, .924, "H86   /   Explorative Folgestudie", ha="right", color=TEAL,
             size=12, weight="bold")
    fig.text(.026, .859, f"Alle 7 Tokens richtig   ·   {N} Fälle je Initialisierung   ·   "
             f"{len(SEEDS)} Initialisierungen   ·   64 Zwischentokens   ·   Balanced / Reweighted",
             size=12, color=MUTED)

    rate = panel(fig, .265, .206, (0, 100), [0, 25, 50, 75, 100], "Exakte Folgen (%)")
    change = panel(fig, .576, .244, (-50, 100), [-50, -25, 0, 25, 50, 75, 100],
                   "Differenz (Prozentpunkte)")
    change.axvspan(5, 100, color=PALE, zorder=-1)
    change.axvline(0, color=MUTED, lw=1.1)
    change.axvline(5, color=TEAL, lw=1.2, ls=(0, (3, 3)))
    change.set_xticklabels(["−50", "−25", "0", "+25", "+50", "+75", "+100"])
    for x, title in [(.026, "Variante"), (.519, "Mittel"), (.866, "Mittel"), (.946, "≥ +5 Pp.")]:
        fig.text(x, .795, title, ha="left" if x < .1 else "center", size=12, weight="bold")
    for i in range(len(results) + 1):
        y = .757 - .545 * i / len(results)
        fig.add_artist(Line2D([.025, .975], [y, y], transform=fig.transFigure,
                              color=GRID, lw=1 if i in (0, 1, len(results)) else .6))
    for i, (values, (title, detail)) in enumerate(zip(results, LABELS, strict=True)):
        y = .757 - .545 * (i + .5) / len(results)
        fig.text(.026, y + .014, title, va="center", weight="bold", size=12)
        fig.text(.026, y - .017, detail, va="center", color=MUTED, size=10)
        dots(rate, i, values)
        fig.text(.519, y, mean(values), ha="center", va="center", weight="bold", size=12)
        if i == 0:
            change.text(0, i, "Referenz", ha="center", va="center", size=10.5, color=MUTED,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 3})
            continue
        gains = [v - b for v, b in zip(values, results[0], strict=True)]
        dots(change, i, gains, paired=True)
        reached = sum(100 * g >= 5 * N for g in gains)
        for x, text in [(.866, mean(gains, signed=True)), (.946, f"{reached}/{len(SEEDS)}")]:
            fig.text(x, y, text, va="center", ha="center", size=12, weight="bold",
                     color=TEAL if reached >= 8 else INK)

    fig.text(.026, .105, "Jeder Punkt steht für eine Initialisierung. Rechts ist die Differenz "
             "zur Referenz mit derselben Seed-Nummer dargestellt.", size=11.5, color=MUTED)
    fig.text(.026, .056, "Grün ab +5 Prozentpunkten. Ein konsistenter Vorteil verlangt diese "
             "Verbesserung bei mindestens 8 von 10 Initialisierungen.", size=11.5, color=TEAL)
    fig.savefig(ROOT / "h86.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
