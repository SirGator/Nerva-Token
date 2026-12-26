"""Plot H70-M position controls and complete correction trials."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import h70_correction_report as behavior
import h70_novelty_report as novelty

INK = "#20334c"
COLORS = ("#b4d7e5", "#31879a", "#00564e")


def main():
    root = Path(__file__).resolve().parents[1]
    paired = novelty.read([root / "h70-position.tsv"], positions=root / "h70-novelty.tsv")
    trials = behavior.read([root / "h70-correction.tsv"])
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.edgecolor": "#c5d0dc", "font.size": 11})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained",
                                     width_ratios=(1.55, 1))
    fig.get_layout_engine().set(w_pad=.12, h_pad=.12)
    left.set_title("Rangquote für Pattern in % · Gemischte Füllfolgen",
                   loc="left", weight="bold", pad=36)
    left.set_xticks(range(3), ["Schlüssel\nzuerst", "Schlüssel an\nzweiter Stelle", "Positionskontrast"])
    left.set(ylim=(0, 110), yticks=(0, 25, 50, 75, 100))
    left.spines[["top", "right"]].set_visible(False)
    left.tick_params(length=0, pad=8)
    left.set_axisbelow(True)
    left.grid(axis="y", color="#e1e7ed")
    left.axhline(50, color=INK, ls="--", lw=1.3, zorder=.8)
    for j, (delay, color) in enumerate(zip((0, 16, 64), COLORS)):
        fillers = novelty.SETS["Mixed" if delay else "Immediate"][0]
        rates = []
        for comparison in novelty.POSITIONS:
            cell = novelty.totals(paired, novelty.SEEDS, fillers, delay, comparison, "Pattern")
            rates.append(100 * (cell["wins"] + .5 * cell["ties"]) / cell["trials"])
        bars = left.bar([x + (j - 1) * .27 for x in range(3)], rates, .245,
                        color=color, label=f"{delay} Fülltokens")
        left.bar_label(bars, labels=[f"{v:.1f}".replace(".", ",") for v in rates],
                       fontsize=10, padding=4)
    left.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncols=3, borderaxespad=0,
                frameon=False, handlelength=1.2, columnspacing=1.4)

    right.set_title("Alle 20 Antworten richtig in %", loc="left", weight="bold", pad=36)
    right.text(0, 1.04, "Nach 64 Fülltokens", transform=right.transAxes)
    right.set_xticks((0, 1), ["Gemischt", "Periodisch"])
    right.set_yticks(range(4), behavior.ARMS)
    right.tick_params(length=0, pad=8)
    matrix = []
    for arm in behavior.ARMS:
        counts = [behavior.totals(trials, behavior.SEEDS, behavior.SETS[group][0], 64, arm)
                  for group in ("Mixed", "Periodic")]
        matrix.append([100 * c["selective"] / c["trials"] for c in counts])
    cmap = LinearSegmentedColormap.from_list("accuracy", ["#f3f6fb", "#84bdc7", "#00564e"])
    right.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=45)
    for i, series in enumerate(matrix):
        for j, rate in enumerate(series):
            right.text(j, i, f"{rate:.2f}".replace(".", ","), ha="center", va="center",
                       color="white" if rate > 32 else INK, weight="bold", fontsize=13)
    fig.savefig(root / "h70-novelty.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
