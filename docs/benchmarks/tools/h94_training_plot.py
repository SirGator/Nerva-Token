"""Render held-out learning curves for the two H94 training budgets."""
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from h94_training import audit

ROOT = Path(__file__).resolve().parents[1]
COLORS = {1000: "#14679b", 10000: "#ae4e25"}


def draw_panel(axis, groups, long, metric):
    widths = (1000,) if long else (1000, 10000)
    seeds = range(13411, 13414) if long else range(13401, 13404)
    updates = range(0, 1025, 256) if long else range(0, 129, 32)
    tokens = [u * 88 / 1000 for u in updates]

    def value(rows, baseline=False):
        if metric == "nll":
            return mean(float(r["bigram_nll" if baseline else "nll"]) for r in rows)
        hits = sum(int(r["bigram_verb_hits" if baseline else "verb_hits"]) for r in rows)
        return 100 * hits / sum(int(r["verb_cases"]) for r in rows)

    for width in widths:
        for mode, style in (("fast", "-"), ("no-write", "--")):
            results = [[groups[width, seed, mode]["validation", u] for seed in seeds] for u in updates]
            width_label = f"{width:,}".replace(",", ".")
            label = f"{width_label} · {'Fast' if mode == 'fast' else 'ohne Schreibung'}"
            axis.plot(tokens, [value(rows) for rows in results], style, color=COLORS[width],
                      marker="o", markersize=4, linewidth=1.6, label=label)
    rows = [[groups[1000, seed, "fast"]["validation", u] for seed in seeds] for u in updates]
    axis.plot(tokens, [value(group, baseline=True) for group in rows], ":",
              color="#53606c", linewidth=1.6, label="Bigramm")
    axis.set_xticks(tokens, [f"{value:.1f}".replace(".", ",") for value in tokens])
    axis.set_axisbelow(True)
    axis.yaxis.grid(color="#e0e7eb", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def main():
    short = audit(ROOT / "h94-training.tsv")
    long = audit(ROOT / "h94-long.tsv", long=True)
    fig, grid = plt.subplots(2, 2, figsize=(10, 6.5))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.76, bottom=0.14, hspace=0.39, wspace=0.28)
    fig.text(0.10, 0.94, "Fast lernt nächste Tokens", fontsize=18, weight="bold")
    fig.text(0.10, 0.89, "Validierung auf getrennten Satzkombinationen · Mittel über drei Initialisierungen", fontsize=10)
    for col, (groups, prolonged) in enumerate(((short, False), (long, True))):
        grid[0, col].set_title("Zwei Korpusdurchläufe" if not prolonged else "Sechzehn Korpusdurchläufe",
                               loc="left", fontsize=12, weight="bold")
        draw_panel(grid[0, col], groups, prolonged, "nll")
        draw_panel(grid[1, col], groups, prolonged, "verbs")
        grid[1, col].set_ylim(-2, 100)
    grid[0, 0].set_ylabel("Verlust (Nats pro Ziel)")
    grid[1, 0].set_ylabel("Korrektes Tierverb (%)")
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.53, 0.86),
               fontsize=8, ncol=5)
    fig.supxlabel("Verarbeitete Zielübergänge (Tausend)", y=0.05, fontsize=11)
    fig.savefig(ROOT / "h94-training.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
