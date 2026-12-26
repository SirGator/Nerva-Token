"""Plot the measured H87 latency and host RSS from the archived TSV."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

from h87_resources import SIZES

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["256", "1.000", "10.000", "50.000", "100.000", "250.000", "500.000", "1 Mio."]


def read(path):
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    keys = [(row["mode"], int(row["neurons"])) for row in rows]
    if keys != [(mode, size) for mode in ("forward", "train") for size in SIZES]:
        raise ValueError(f"{path}: expected both modes throughout the scaling ladder")
    return rows


def series(axis, rows, mode, quantity, label, color, marker, unit=1):
    values = [
        (int(row["neurons"]), float(row[quantity]) / unit)
        for row in rows
        if row["mode"] == mode and row["exit_code"] == "0" and row[quantity] != "NA"
    ]
    if values:
        x, y = zip(*values)
        axis.plot(x, y, color=color, marker=marker, markersize=5, linewidth=1.6, label=label)


def main():
    rows = read(ROOT / "h87-resources.tsv")
    fig, (time, memory) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    fig.subplots_adjust(left=0.1, right=0.96, top=0.86, bottom=0.15, hspace=0.37)
    fig.text(0.1, 0.94, "Fast-Dynamik bis zu einer Million Neuronen", fontsize=17, weight="bold")
    fig.text(0.1, 0.90, "Ryzen 9 7900X · 16 Kanten je Neuron · je ein CPU-Lauf pro Größe", fontsize=10)
    build, forward, train = "#566d7a", "#136cb0", "#aa4128"
    series(time, rows, "forward", "build_seconds", "Initialisierung mit Kalibrierung", build, "^")
    series(time, rows, "forward", "forward_seconds", "79 Tokens vorwärts", forward, "o")
    series(time, rows, "train", "update_seconds", "Gradient und Update für 16 Tokens", train, "s")
    series(memory, rows, "forward", "peak_rss_kib", "Vorwärtstest", forward, "o", 1024**2)
    series(memory, rows, "train", "peak_rss_kib", "Trainingstest", train, "s", 1024**2)
    for axis, unit in ((time, "Sekunden"), (memory, "GiB RAM")):
        axis.set(xscale="log", yscale="log", ylabel=unit)
        axis.yaxis.grid(True, which="major", linewidth=0.7, color="#e1e6ea")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, loc="upper left", fontsize=9)
    memory.set_title("Prozessspitze einschließlich Modellaufbau", loc="left", fontsize=11)
    memory.xaxis.set_major_locator(FixedLocator(SIZES))
    memory.set_xticks(SIZES, labels=LABELS)
    memory.tick_params(axis="x", labelsize=9)
    memory.set_xlabel("Neuronen (logarithmische Skala)", labelpad=9)
    fig.savefig(ROOT / "h87-resources.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
