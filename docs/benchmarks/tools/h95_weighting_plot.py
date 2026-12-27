"""Compare the native verb decision and the fitted readout on the H95 state."""
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from h95_weighting import SEEDS, audit, readout

ROOT = Path(__file__).resolve().parents[1]
BLUE = "#20618b"
GREEN = "#007262"
BROWN = "#aa4c28"


def percentage(value):
    return f"{value:.1f} %".replace(".", ",")


def main():
    train, pairs = audit(ROOT)
    states = (
        readout(ROOT, normalized=True),
        readout(ROOT, trained=True, normalized=True),
    )
    native = []
    ridge = []
    for group, step, key in zip(states, (0, 1024), ("fast", "1")):
        native.append(100 * sum(pairs[1000, s, "fast", 1]["test", step]["restricted"]
                                for s in SEEDS) / 192)
        ridge.append(100 * sum(sum(group[s, key, 250].values())
                               for s in SEEDS) / 192)

    fig, (error, verb) = plt.subplots(1, 2, figsize=(10, 4.7))
    fig.subplots_adjust(left=0.1, right=0.96, top=0.73, bottom=0.22, wspace=0.41)
    fig.text(0.10, 0.94, "Dasselbe Netz, dieselbe Tierverb-Aufgabe", fontsize=17, weight="bold")
    fig.text(0.10, 0.88, "1.000 Neuronen · drei Initialisierungen · 64 Testtexte je Netz", fontsize=10)

    weights = (1, 8, 32)
    for mode, color, label in (("fast", BLUE, "Fast"), ("no-write", BROWN, "Ohne Schreiben")):
        nll = [mean(float(train[1000, s, mode, w]["test", 1024]["nll"]) for s in SEEDS)
               for w in weights]
        error.plot(range(3), nll, marker="o", color=color, label=label)
    error.set_title("Gesamter Testverlust", loc="left", fontsize=12, weight="bold")
    error.set_xticks(range(3), [str(w) for w in weights])
    error.set_xlabel("Gewicht des Tierverbs")
    error.set_ylabel("Nats pro Ziel")
    error.legend(frameon=False, loc="upper left", fontsize=9)

    left = verb.bar([-0.18, 0.82], native, width=0.33, color=BLUE, label="Nativer Kopf")
    right = verb.bar([0.18, 1.18], ridge, width=0.33, color=GREEN, label="Gezielte Auslese")
    for group in (left, right):
        verb.bar_label(group, labels=[percentage(rect.get_height()) for rect in group],
                       fontsize=10, padding=3)
    verb.set_title("Korrektes Tierverb", loc="left", fontsize=12, weight="bold")
    verb.set_xticks((0, 1), ("Initialisiert", "Nach 1.024 Updates"))
    verb.set_ylim(0, 110)
    verb.set_ylabel("Treffer unter acht Verben (%)")
    verb.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, ncol=2, fontsize=9)
    for axis in (error, verb):
        axis.set_axisbelow(True)
        axis.yaxis.grid(color="#e0e7eb", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "h95-weighting.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
