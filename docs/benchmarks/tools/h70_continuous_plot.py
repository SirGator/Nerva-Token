"""Plot the two H70-J Open diagnostics from the audited archives (Matplotlib)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import h70_cross_report as cross
import h70_timeline_report as timeline


def main():
    root = Path(__file__).resolve().parents[1]
    stream = timeline.read([root / "h70-timeline.tsv"])
    transfer = cross.read([root / "h70-cross.tsv"])
    seeds, fillers = cross.SEEDS, cross.FILLERS
    ink = "#172f49"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#c5d0dc"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), width_ratios=(1.45, 1),
                                     layout="constrained")
    left.set_title("Abruf im Verlauf", loc="left", weight="bold", pad=14)
    left.set(xlabel="Anzahl der Fülltokens", ylabel="Vollständige Vierergruppen (%)",
             xlim=(-1, 66), ylim=(0, 105), xticks=range(0, 65, 8))
    left.spines[["top", "right"]].set_visible(False)
    left.grid(axis="y", color="#e1e7ed")
    for mode, name, color in [("Pause", "Schreiben pausiert", "#087d72"),
                              ("Full", "Reguläres Schreiben", "#b74721")]:
        values = []
        for seed in seeds:
            curve = [100 * sum(stream[seed, f, "Open", d, mode]["all_correct"] for f in fillers)
                     / (timeline.TRIALS * len(fillers)) for d in timeline.DELAYS]
            values.append(curve)
            left.plot(timeline.DELAYS, curve, color=color, alpha=0.16, linewidth=1)
        means = [sum(column) / len(seeds) for column in zip(*values)]
        left.plot(timeline.DELAYS, means, "o-", color=color, label=name, markersize=4, linewidth=2.5)
    left.legend(loc="lower left", frameon=False)
    right.set_title("Abruf nach 64 Fülltokens (%)", loc="left", weight="bold", pad=14)
    right.set(xlabel="Füllfolge im Test", ylabel="Füllfolge im Kopftraining")
    right.set_xticks(range(len(fillers)), fillers)
    right.set_yticks(range(len(fillers)), fillers)
    matrix = []
    for train in fillers:
        row = []
        for test in fillers:
            cells = [transfer[seed, "Open", train, test] for seed in seeds]
            row.append(100 * sum(c["all_correct"] for c in cells) / sum(c["trials"] for c in cells))
        matrix.append(row)
    cmap = LinearSegmentedColormap.from_list("transfer", ["#f4f8fc", "#83c6c1", "#005753"])
    right.imshow(matrix, cmap=cmap, vmin=0, vmax=100)
    for i, row in enumerate(matrix):
        for j, rate in enumerate(row):
            right.text(j, i, f"{rate:.1f}".replace(".", ","), ha="center", va="center",
                       color="white" if rate > 70 else ink, weight="bold" if i == j else "normal")
    fig.savefig(root / "h70-continuous.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
