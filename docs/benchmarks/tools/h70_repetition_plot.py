"""Plot interference and complete changes after 64 fillers in H70-L."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

import h70_accumulation_report as traces
import h70_repetition_report as behavior

INK = "#20334c"
TEAL = "#006c64"


def main():
    root = Path(__file__).resolve().parents[1]
    rows = behavior.read([root / "h70-repetition.tsv"])
    measured = traces.read([root / "h70-accumulation.tsv"])
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.edgecolor": "#c5d0dc"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.3), layout="constrained",
                                     width_ratios=(1, 1.16))
    left.set_title("Schreibbeiträge ohne Dämpfung", loc="left", weight="bold", pad=15)
    totals = [traces.totals(measured, traces.SEEDS, fillers, "Off", 64)
              for fillers in traces.SETS.values()]
    gross = [float(t["sum_effective"] / t["edges"]) for t in totals]
    net = [float(t["sum_net"] / t["edges"]) for t in totals]
    left.set(xlabel="Gleiche Viererblöcke hintereinander", ylabel="Mittlere Summe pro Synapse",
             ylim=(0, .39))
    left.set_xticks(range(3), ["1", "4", "16"])
    left.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ",")))
    left.spines[["top", "right"]].set_visible(False)
    left.set_axisbelow(True)
    left.grid(axis="y", color="#e1e7ed")
    left.bar(range(3), gross, .56, color="#b4d7e5", label="Summe der Beträge")
    left.bar(range(3), net, .56, color=TEAL, label="Betrag der Summe")
    for x, (n, g) in enumerate(zip(net, gross)):
        left.text(x, n/2, f"{100*n/g:.1f} %".replace(".", ","), weight="bold",
                  ha="center", va="center", color="white")
    left.legend(loc="upper left", frameon=False, fontsize=9.8)

    right.set_title("16 gleiche Blöcke · Treffer in %", loc="left", weight="bold", pad=15)
    right.set_xticks(range(4), ["Vier Werte\nvorher", "Beide neuen\nWerte", "Übrige Werte\nerhalten", "Alle zwölf\nAntworten"])
    right.set_yticks(range(4), ["Unverändert", "Halbiert", "Gleiche Richtung\ngedämpft", "Depression"])
    right.tick_params(length=0, pad=8, labelsize=9.5)
    columns = ("before_all", "paired_update", "paired_preserved", "before_and_after")
    matrix = []
    for group in behavior.GROUPS:
        c = behavior.totals(rows, behavior.SEEDS, "R16", group, 64)
        matrix.append([100 * c[key] / c["trials"] for key in columns])
    cmap = LinearSegmentedColormap.from_list("accuracy", ["#f3f6fb", "#84bdc7", "#00564e"])
    right.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    for i, series in enumerate(matrix):
        for j, rate in enumerate(series):
            right.text(j, i, f"{rate:.2f}".replace(".", ","), ha="center", va="center",
                       color="white" if rate > 70 else INK, weight="bold" if j == 3 else "normal")
    fig.savefig(root / "h70-repetition.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
