"""Reproduce the H82 recall and write timing figure from archived counts."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import h82_report as report

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED = "#20334c", "#405875"
MODES = ("End", "Half", "Local", "Late", "Fast")
KINDS = {"Mixed": ("Gemischt", "#00564e"), "Periodic": ("Periodisch", "#77b7c4")}


def main():
    rows = report.read(ROOT / "h82.tsv")
    cells = {kind: [report.totals(rows, (*report.BASE, m), (kind, 64)) for m in MODES]
             for kind in KINDS}
    phases, changes = [], []
    for cell in cells["Mixed"]:
        counts = [cell[m] for m in report.PHASES]
        phases.append([100 * count / sum(counts) for count in counts])
        changes.append(cell["changed"] / cell["events"])

    plt.rcParams.update({"text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.edgecolor": "#c5d0dc", "font.size": 11.5})
    fig = plt.figure(figsize=(13.2, 5.3))
    left = fig.add_axes([.09, .205, .345, .56])
    middle = fig.add_axes([.475, .205, .26, .56], sharey=left)
    right = fig.add_axes([.765, .205, .218, .56], sharey=left)
    fig.text(.017, .914, "Vier von vier Antworten richtig (%)", weight="bold", fontsize=14)
    fig.text(.017, .838, "64 Fülltokens · je 1.200 Fälle", color=MUTED)
    fig.text(.474, .914, "Freigaben nach Schritt (%)", weight="bold", fontsize=14)
    fig.text(.765, .914, "Spuränderungen je Eingabe", weight="bold", fontsize=13.5)
    fig.text(.474, .838, "64 gemischte Fülltokens", color=MUTED)
    fig.text(.765, .838, "64 gemischte Fülltokens", color=MUTED)
    for ax in (left, right):
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e7ed")
        ax.spines[["top", "right", "left"]].set_visible(False)
    left.set(ylim=(4.5, -.5), xlim=(0, 104), xticks=range(0, 101, 20))
    left.set_yticks(range(5), MODES, weight="bold", fontsize=12)
    for j, (kind, (name, color)) in enumerate(KINDS.items()):
        rates = [100 * cell["all"] / cell["trials"] for cell in cells[kind]]
        bars = left.barh([i + (j - .5) * .36 for i in range(5)], rates,
                         height=.315, color=color, label=name)
        left.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in rates],
                       fontsize=10.5, padding=4, weight="bold")
    left.legend(loc="lower right", bbox_to_anchor=(1, 1.10), ncols=2, frameon=False,
                borderaxespad=0, handlelength=1, columnspacing=1.1, handletextpad=.45)

    cmap = LinearSegmentedColormap.from_list("phase", ["#f1f5fa", "#234971"])
    middle.imshow(phases, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    middle.set_xticks(range(4), ["1", "2", "3", "4"])
    middle.tick_params(length=0, pad=7, labelleft=False)
    for i, series in enumerate(phases):
        for j, share in enumerate(series):
            label = f"{share:.1f}".replace(".", ",") if 0 < share < 100 else str(int(share))
            middle.text(j, i, label, ha="center", va="center", weight="bold",
                        color="white" if share >= 64 else INK)
    for i in range(4):
        middle.axhline(i + .5, color="white", lw=1.5)

    right.tick_params(labelleft=False)
    right.set(xlim=(0, 2750), xticks=(0, 1000, 2000), xticklabels=("0", "1.000", "2.000"))
    bars = right.barh(range(5), changes, height=.54, color="#ab5b31")
    right.bar_label(bars, labels=[f"{v:,.0f}".replace(",", ".") for v in changes],
                    padding=4, weight="bold")
    fig.text(.017, .068, "Rechteckreiz ohne Zusatzhemmung · 10 Graphen · Mehrere Änderungen derselben Synapsenspur je Eingabe zählen einzeln.",
             color=MUTED, fontsize=11)
    fig.savefig(ROOT / "h82.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
