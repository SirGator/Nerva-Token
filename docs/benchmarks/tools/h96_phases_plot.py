"""Render held-out quality and graph counts through the Fast training phases."""
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from h96_phases import audit

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (13501, 13502, 13503)
ARMS = {
    "fixed": ("Fester Graph", "#526473", "o", "-"),
    "scheduled": ("Phasen", "#396ca8", "s", "--"),
    "local": ("Phasen + Oja", "#a14c25", "^", ":"),
    "plastic": ("Phasen + Oja + Struktur", "#007667", "D", "-"),
}


def phase_background(axis, ymax):
    axis.axvspan(0, 256, color="#eaf4fb", zorder=0)
    axis.axvspan(256, 512, color="#eef6ee", zorder=0)
    axis.axvspan(512, 1024, color="#f4f3f0", zorder=0)
    for center, title in ((128, "Entwicklung"), (384, "Stabilisierung"), (768, "Fine-Tuning")):
        axis.text(center, ymax, title, ha="center", va="bottom", fontsize=9, color="#435361")


def main():
    runs = audit(ROOT / "h96-phases.tsv")
    fig, (quality, topology) = plt.subplots(2, 1, figsize=(9.5, 6), sharex=True)
    fig.subplots_adjust(left=0.11, right=0.9, top=0.80, bottom=0.13, hspace=0.45)
    fig.text(0.11, 0.94, "Fast-Sprachtraining in drei Phasen", fontsize=17, weight="bold")
    fig.text(0.11, 0.89, "1.000 Ausgangsneuronen · drei Initialisierungen je Arm", fontsize=10)

    for arm, (title, color, marker, style) in ARMS.items():
        by_seed = [[r for r in runs[1000, seed, arm] if r["stage"] == "validation"] for seed in SEEDS]
        x = [int(r["update"]) for r in by_seed[0]]
        y = [mean(float(r["nll"]) for r in group) for group in zip(*by_seed, strict=True)]
        quality.plot(x, y, color=color, marker=marker, linestyle=style, label=title, markersize=4)
    phase_background(quality, 5.26)
    quality.set_ylim(0.5, 5.65)
    quality.set_ylabel("Validierungsverlust\n(Nats pro Ziel)")
    handles, labels = quality.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 0.86),
               fontsize=8, ncol=4)

    edge_axis = topology.twinx()
    plastic = [r for r in runs[1000, SEEDS[0], "plastic"] if r["stage"] in ("build", "train")]
    x = [int(r["update"]) for r in plastic]
    topology.plot(x, [int(r["live_neurons"]) for r in plastic], color="#007667", linewidth=1.8)
    edge_axis.plot(x, [int(r["live_edges"]) for r in plastic], color="#a14c25", linewidth=1.8)
    phase_background(topology, 1065)
    topology.set_ylim(994, 1076)
    edge_axis.set_ylim(15570, 16215)
    edge_axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", ".")))
    topology.set_ylabel("Neuronen", color="#007667")
    topology.set_title("Strukturverändernder Arm · Initialisierung 13501", loc="left", fontsize=10)
    edge_axis.set_ylabel("Synapsen", color="#a14c25")
    topology.tick_params(axis="y", colors="#007667")
    edge_axis.tick_params(axis="y", colors="#a14c25")
    topology.set_xlabel("Optimiererschritte")
    topology.set_xticks((0, 128, 256, 384, 512, 640, 768, 896, 1024),
                        ("0", "128", "256", "384", "512", "640", "768", "896", "1.024"))
    for axis in (quality, topology, edge_axis):
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
    quality.yaxis.grid(color="#dde6ea", linewidth=0.7)
    quality.spines["right"].set_visible(False)
    fig.savefig(ROOT / "h96-phases.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
