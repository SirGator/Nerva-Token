"""Reproduce the H75–H81 figure from the three archived measurements."""

import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

import h75_report as report

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED = "#20334c", "#405875"
KINDS = {"Mixed": ("Gemischt", "#00564e"), "Periodic": ("Periodisch", "#77b7c4")}
# The report checks A/B identity for recall and books. Timing stays separate.
ARMS = {"B": "A/B   1× am Tokenende", "C": "C   4× bei Dauerreiz",
        "D": "D   4× bei Kurzimpuls", "E": "E   4× bei Überlappung",
        "F": "F   4×, adaptive Auslese"}


def cpu_medians():
    samples = {arm: {} for arm in report.ARMS}
    with (ROOT / "h75-cost.tsv").open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            times = samples[row["arm"]]
            i = int(row["repeat"])
            if (i in times or int(row["events"]) != 1024 or int(row["ticks"]) != 4096
                    or int(row["seed"]) != 10101 or int(row["us"]) <= 0):
                raise ValueError(f"invalid H75 timing: {row}")
            times[i] = int(row["us"])
    if any(set(values) != set(range(6)) for values in samples.values()):
        raise ValueError("incomplete H75 timings")
    return {arm: median(values.values()) / 1000 for arm, values in samples.items()}


def fmt(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def main():
    recall = report.read(ROOT / "h75-recall.tsv")
    books = report.read(ROOT / "h75-books.tsv", books=True)
    times = cpu_medians()
    sums = {(a, kind): report.totals(recall[s, kind, 64, a] for s in report.SEEDS)
            for a in ARMS for kind in KINDS}
    controls = {(arm, kind): sum(report.controlled(recall[s, kind, 64, arm],
                                                  recall[s, kind, 64, ref]) for s in report.SEEDS)
                for arm, ref in report.COMPARISONS for kind in KINDS}
    flagged = {key: n for key, n in controls.items() if n < len(report.SEEDS)}
    if set(flagged) != {("C", "Periodic")}:
        raise ValueError("update the write-control note for these data")

    plt.rcParams.update({"text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.edgecolor": "#c5d0dc", "font.size": 11.5})
    fig = plt.figure(figsize=(13.2, 5.7))
    left = fig.add_axes([.19, .218, .395, .56])
    right = fig.add_axes([.606, .218, .385, .56], sharey=left)
    fig.text(.017, .923, "Vier von vier Antworten richtig (%)", weight="bold", fontsize=15)
    fig.text(.017, .854, "64 Fülltokens · je 1.200 Fälle", color=MUTED)
    fig.text(.017, .788, "Schreibvorgänge pro Token", fontsize=11, color=MUTED)
    left.set(ylim=(4.5, -.5), xlim=(0, 100), xticks=range(0, 101, 20))
    left.set_yticks(range(5), ARMS.values())
    left.tick_params(length=0, pad=7)
    left.set_axisbelow(True)
    left.grid(axis="x", color="#e1e7ed")
    left.spines[["top", "right"]].set_visible(False)
    for k, (kind, (label, color)) in enumerate(KINDS.items()):
        cells = [sums[a, kind] for a in ARMS]
        rates = [100 * cell["all"] / cell["trials"] for cell in cells]
        bars = left.barh([i + (k - .5) * .36 for i in range(5)], rates,
                         height=.315, color=color, label=label)
        labels = [fmt(rate) + ("*" if (a, kind) in flagged else "") for a, rate in zip(ARMS, rates)]
        left.bar_label(bars, labels=labels, fontsize=11, padding=4, weight="bold")
    left.legend(loc="lower right", bbox_to_anchor=(1, 1.10), ncols=2, frameon=False,
                borderaxespad=0, handlelength=1.1, columnspacing=1.2)

    right.set(xlim=(0, 4))
    right.set_axis_off()
    for x, title, caption in [(1, "Werttausch (%)", "Beide Antworten richtig"),
                              (2.5, "Buchtext", "NLL ↓"), (3.5, "CPU-Zeit", "Median ↓")]:
        right.text(x / 4, 1.26, title, transform=right.transAxes, ha="center",
                   weight="bold", fontsize=13)
        right.text(x / 4, 1.14, caption, transform=right.transAxes, ha="center", color=MUTED)
    for j, label in enumerate(["Gemischt", "Periodisch", "Nats/Token", "ms"]):
        right.text((j + .5) / 4, 1.03, label, transform=right.transAxes, ha="center", fontsize=11)
    cmap = LinearSegmentedColormap.from_list("paired", [(0, "#ecf5f6"), (.65, "#85b8b6"), (1, "#00564e")])
    for i, arm in enumerate(ARMS):
        cells = [sums[arm, kind] for kind in KINDS]
        paired = [cell["distinct"] / cell["pairs"] for cell in cells]
        nll = report.totals(row for key, row in books.items() if key[-1] == arm)["nll"]
        time = " / ".join(fmt(times[a], 1) for a in ("AB" if arm == "B" else arm))
        values = [*(fmt(100 * value) for value in paired), fmt(nll, 5), time]
        for j, value in enumerate(values):
            bg = cmap(paired[j]) if j < 2 else ("#eef2f7" if i % 2 == 0 else "#f8fafc")
            right.add_patch(Rectangle((j, i - .5), 1, 1, facecolor=bg, edgecolor="white", lw=1.5))
            right.text(j + .5, i, value, ha="center", va="center", fontsize=11.5,
                       color="white" if j < 2 and paired[j] >= .76 else INK,
                       weight="bold" if j < 2 else "normal")

    n = flagged["C", "Periodic"]
    fig.text(.017, .083, f"* Bei periodischen Fülltokens lag C bei {n} von 10 Graphen innerhalb von ±10 % der Schreibmenge von B.")
    fig.text(.017, .024, "Abruf mit 4 Schritten pro Token · Buchtext mit 2 Schritten und 2.048 Zielen · CPU-Zeit aus 6 Läufen mit je 1.024 Ereignissen",
             fontsize=10.5, color=MUTED)
    fig.savefig(ROOT / "h75.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
