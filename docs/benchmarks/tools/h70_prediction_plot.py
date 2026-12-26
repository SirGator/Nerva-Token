"""Plot mean H70-N gain and paired ranks after coefficient restoration."""

from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import h70_forecast_memory_report as memory
import h70_prediction_report as prediction

INK = "#20334c"


def main():
    root = Path(__file__).resolve().parents[1]
    original = root / "h70-prediction.tsv"
    paired = prediction.read([original])
    intervention = memory.read([root / "h70-forecast-memory.tsv"], reference=original)
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.edgecolor": "#c5d0dc", "font.size": 11})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained",
                                     width_ratios=(1.58, 1))
    fig.get_layout_engine().set(w_pad=.12, h_pad=.12)
    left.set_title("Mittlere Freigabe in % · Erste Position",
                   loc="left", weight="bold", pad=36)
    left.set_xticks(range(4), ["Sofort", "16 Durchgänge\nderselben Folge",
                               "64 gemischte\nFülltokens", "64 periodische\nFülltokens"])
    left.set(ylim=(0, 37), yticks=range(0, 36, 5))
    left.spines[["top", "right"]].set_visible(False)
    left.tick_params(length=0, pad=8)
    left.set_axisbelow(True)
    left.grid(axis="y", color="#e1e7ed")
    means = []
    for group in ("Immediate", "Cycle", "Mixed", "Periodic"):
        fillers, delays = prediction.SETS[group]
        cell = prediction.totals(paired, prediction.SEEDS, fillers, max(delays), "First", "Gain")
        means.append([100 * cell[field] / cell["trials"] for field in ("left_sum", "right_sum")])
    for j, (label, color) in enumerate((("Korrektur", "#00564e"), ("Bestätigung", "#84bdc7"))):
        rates = [pair[j] for pair in means]
        bars = left.bar([x + (j - .5) * .405 for x in range(4)], rates, .37, color=color, label=label)
        left.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in rates],
                       fontsize=10, padding=4)
    left.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncols=2, borderaxespad=0,
                frameon=False, handlelength=1.2, columnspacing=1.4)

    right.set_title("Rangquote der Freigabe in %", loc="left", weight="bold", pad=36)
    right.text(0, 1.04, "Nach 64 Fülltokens", transform=right.transAxes)
    right.set_xticks((0, 1), ["Ohne Eingriff", "Koeffizienten\nwiederhergestellt"])
    right.set_yticks(range(4), [f"{kind}\n{n}. Position"
                               for kind in ("Gemischt", "Periodisch") for n in (1, 2)])
    right.tick_params(length=0, pad=8)
    matrix = []
    for group, position in product(("Mixed", "Periodic"), ("First", "Second")):
        fillers = memory.SETS[group][0]
        cells = [memory.totals(intervention, memory.SEEDS, fillers, 64, comp, "Gain")
                 for comp in (position, "Restore" + position)]
        matrix.append([100 * (cell["wins"] + .5 * cell["ties"]) / cell["trials"] for cell in cells])
    cmap = LinearSegmentedColormap.from_list("rank", [(0, "#f3f6fb"), (.7, "#84bdc7"), (1, "#00564e")])
    right.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    right.axhline(1.5, color="white", lw=2)
    for i, series in enumerate(matrix):
        for j, rate in enumerate(series):
            right.text(j, i, f"{rate:.2f}".replace(".", ","), ha="center", va="center",
                       color="white" if rate > 84 else INK, weight="bold", fontsize=13)
    fig.savefig(root / "h70-prediction.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
