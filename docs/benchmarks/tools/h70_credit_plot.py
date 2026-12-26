"""Plot paired changes and full-case success rates from archived H70-O counts."""

from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import h70_credit_report as credit

INK = "#20334c"
GAIN = "#00564e"
LOSS = "#ae452e"


def main():
    root = Path(__file__).resolve().parents[1]
    rows = credit.read([root / "h70-credit.tsv"])
    mixed, matrix = [], []
    for group, context in product(("Mixed", "Periodic"), credit.CONTEXTS):
        fillers = credit.SETS[group][0]
        cells = {arm: credit.totals(rows, credit.SEEDS, fillers, 64, context, arm)
                 for arm in credit.ARMS}
        if group == "Mixed":
            mixed.append(cells["Credit"])
        ref = cells["Predict"]
        differences = {arm: 100 * (cell["selective"] - ref["selective"]) / ref["trials"]
                       for arm, cell in cells.items()}
        matrix.append([differences["Credit"], differences["Reverse"],
                       (differences["RandomA"] + differences["RandomB"]) / 2])

    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.edgecolor": "#c5d0dc", "font.size": 11})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained",
                                     width_ratios=(1, 1.12))
    fig.get_layout_engine().set(w_pad=.12, h_pad=.12, wspace=.04)
    left.set_title("Gesamttreffer · Credit gegenüber Predict", loc="left", weight="bold", pad=32)
    trials = f'{mixed[0]["trials"]:,}'.replace(",", ".")
    left.text(0, 1.04, f"64 gemischte Fülltokens · je {trials} Fälle", transform=left.transAxes)
    left.set_xticks(range(2), credit.CONTEXTS)
    left.set(ylim=(0, 620), yticks=range(0, 501, 100))
    left.spines[["top", "right"]].set_visible(False)
    left.tick_params(length=0, pad=8)
    left.set_axisbelow(True)
    left.grid(axis="y", color="#e1e7ed")
    for j, (field, label, color) in enumerate((("gained", "Gewonnen", GAIN),
                                              ("lost", "Verloren", LOSS))):
        values = [cell[field] for cell in mixed]
        bars = left.bar([x + (j - .5) * .35 for x in range(2)], values, .32,
                        color=color, label=label)
        left.bar_label(bars, padding=4, weight="bold", fontsize=12)
    left.legend(loc="upper left", frameon=False, ncols=2, handlelength=1.2, columnspacing=1.5)

    right.set_title("20 von 20 Antworten richtig · 64 Fülltokens", loc="left", weight="bold", pad=32)
    right.text(0, 1.04, "Differenz zu Predict in Prozentpunkten", transform=right.transAxes)
    right.set_xticks(range(3), ["Credit", "Reverse", "Ø Zufall A/B"])
    right.set_yticks(range(4), [f"{kind}\n{context}"
                                for kind in ("Gemischt", "Periodisch") for context in credit.CONTEXTS])
    right.tick_params(length=0, pad=8)
    cmap = LinearSegmentedColormap.from_list("credit", [LOSS, "#f5f7fa", GAIN])
    limit = max(abs(value) for series in matrix for value in series)
    right.imshow(matrix, aspect="auto", cmap=cmap, vmin=-limit, vmax=limit)
    right.axhline(1.5, color="white", lw=2.5)
    for i, series in enumerate(matrix):
        for j, value in enumerate(series):
            label = f"{value:+.2f}".replace(".", ",").replace("-", "−")
            right.text(j, i, label, ha="center", va="center", weight="bold", fontsize=13,
                       color="white" if abs(value) > .7 * limit else "#081a30")
    fig.savefig(root / "h70-credit.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
