"""Reproduce the H83 mixed-filler intervention figure from archived counts."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED = "#20334c", "#405875"
TEAL, RUST = "#00645d", "#a94e22"


def rates(name, fields):
    cells = {}
    with (ROOT / f"h83-{name}.tsv").open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["kind"] == "Mixed" and not row.get("stage", "").startswith("Other"):
                key = tuple(row[m] for m in fields)
                group = cells.setdefault(key, {})
                if row["seed"] in group or int(row["trials"]) != 972:
                    raise ValueError(f"Unexpected data for {key}")
                group[row["seed"]] = int(row["old"])
    if any(len(group) != 10 for group in cells.values()):
        raise ValueError("Expected ten graphs per condition")
    return {key: 100 * sum(group.values()) / 9720 for key, group in cells.items()}


def number(rate):
    return f"{rate:.2f}".replace(".", ",")


def trajectory(ax, before, data):
    ax.set(xlim=(-.28, 5.94), xticks=range(5), xticklabels=["Vorher", "T1", "T2", "T3", "T4"])
    for stimulus, label, color in (("Silent", "Ohne Werteingabe", TEAL),
                                   ("Value", "Mit Werteingabe", RUST)):
        fast, hold = ([before, *(data[stimulus, mode, f"T{i}"] for i in range(1, 5))]
                      for mode in ("Fast", "Hold"))
        ax.plot(fast, color=color, lw=2.8)
        ax.plot(range(1, 5), hold[1:], "o", ms=10, mfc="white", mec=color, mew=1.6)
        ax.plot(range(1, 5), fast[1:], "o", ms=4.8, color=color)
        for x in range(1, 4):
            ax.text(x, fast[x] + (3 if stimulus == "Silent" else -6.5),
                    number(fast[x]), ha="center", color=color, fontsize=11)
        y = fast[4]
        ax.text(4.23, y + 5.1, label, color=color, weight="bold", va="center")
        for dy, tag, rate in ((-.4, "Fast", fast[4]), (-6, "Hold", hold[4])):
            ax.text(4.23, y + dy, tag, color=color, va="center")
            ax.text(5.61, y + dy, number(rate), ha="right", color=color, va="center", weight="bold")
    ax.plot(0, before, "o", ms=8, color=INK)
    ax.text(0, before + 3.5, number(before), ha="center", weight="bold")


def recall(ax, data):
    ax.set(xlim=(-.31, 1.86), xticks=[0, 1], xticklabels=["Warten", "Erster Schlüssel erneut"])
    for suffix, label, color in (("", "Lesen an", TEAL), ("Off", "Lesen aus", RUST)):
        wait, key = [data["Value", "Fast", s + suffix] for s in ("Wait", "Key")]
        ax.plot([wait, key], "o-", color=color, lw=2.8, ms=8)
        ax.text(-.06, wait + (-2 if suffix else 2), number(wait), color=color,
                va="center", ha="right", weight="bold")
        ax.text(1.09, key + 2.7, label, color=color, va="center")
        ax.text(1.09, key - 2.7, number(key), color=color, weight="bold", va="center")


def main():
    decoded = rates("decode", ("feature",))
    data = rates("intervention", ("input", "writes", "stage"))
    if data["Value", "Fast", "T4"] != decoded["After",]:
        raise ValueError("T4 disagrees with the initial decode experiment")
    plt.rcParams.update({"text.color": INK, "xtick.color": INK, "ytick.color": MUTED,
                         "axes.edgecolor": "#c5d0dc", "font.size": 11.5})
    fig = plt.figure(figsize=(13.2, 5.65))
    fig.text(.017, .914, "Alter Wert richtig ausgelesen (%)", weight="bold", fontsize=16)
    fig.text(.98, .916, "64 gemischte Ablenkungen · 10 Graphen · je 9.720 Fälle", ha="right", color=MUTED)
    fig.text(.017, .806, "Während der letzten vier Eingabeschritte", weight="bold", fontsize=13.5)
    fig.text(.017, .744, "Fast schreibt lokal (Punkt) · Hold stoppt das Schreiben (Ring)", color=MUTED)
    fig.text(.614, .806, "Vier Schritte später", weight="bold", fontsize=13.5)
    fig.text(.614, .744, "Nach Werteingabe mit Fast · jetzt ohne Schreiben", color=MUTED)
    left = fig.add_axes([.055, .185, .522, .505])
    right = fig.add_axes([.649, .185, .334, .505])
    for ax in (left, right):
        ax.set(ylim=(30, 101), yticks=range(30, 101, 10))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e7ed")
        ax.tick_params(length=0, pad=6)
        ax.spines[["top", "left", "right"]].set_visible(False)
    trajectory(left, decoded["Before",], data)
    recall(right, data)
    fig.text(.017, .045, "Für jede Bedingung und jeden Messzeitpunkt wurde ein eigener linearer Lesekopf trainiert. "
             "Die Zahlen bei T1 bis T3 gelten für Fast.", color=MUTED)
    fig.savefig(ROOT / "h83-intervention.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
