"""Plot archived LiveOpen results for H70-K and its cyclic follow-up."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import h70_diversity_report as diversity
import h70_periodic_report as periodic
import h70_robust_report as robust

INK, BLUE, GREEN, RUST = "#1f314a", "#345fa8", "#04796e", "#b54422"


def rate(counts, field):
    return 100 * counts[field] / counts["trials"]


def percent(value):
    return f"{value:.1f}".replace(".", ",") + " %"


def main():
    root = Path(__file__).resolve().parents[1]
    rows = diversity.read([root / "h70-diversity.tsv"])
    masks = robust.read([root / "h70-robust.tsv"])
    extra = periodic.read([root / "h70-periodic.tsv"])
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.edgecolor": "#c5d0dc"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.7), layout="constrained")
    for panel in left, right:
        panel.spines[["top", "right"]].set_visible(False)
        panel.set(ylim=(0, 100), yticks=range(0, 101, 20))
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#e1e7ed")
    left.set_title("16 unbekannte gemischte Folgen", loc="left", weight="bold", pad=15)
    left.set(xlabel="Verschiedene Füllfolgen im Training", ylabel="Trefferquote (%)", xlim=(-.12, 3.8))
    groups = ["D1", "D4", "D24", "D216"]
    left.set_xticks(range(len(groups)), [g[1:] for g in groups])
    seeds, fillers = diversity.COHORTS["random"]
    totals = [diversity.totals(rows, seeds, fillers, "LiveOpen", 64, g) for g in groups]
    common = [robust.totals(masks, seeds, fillers, "LiveOpen", g) for g in groups]
    for series, name, color, marker in [
        ([rate(c, "before_all") for c in totals], "Abruf im Mittel", BLUE, "o"),
        ([rate(c, "before_and_after") for c in totals], "Vollständige Änderung", GREEN, "s"),
        ([100 * n / t for t, _, n, _ in common], "Abruf bei allen 16 Folgen", RUST, "^"),
    ]:
        left.plot(series, marker=marker, color=color, label=name, markersize=6, linewidth=2.3, clip_on=False, zorder=3)
        left.text(3.12, series[-1], percent(series[-1]), color=color, va="center", weight="bold")
    left.legend(loc="upper left", frameon=False, fontsize=9.6)

    right.set_title("Zusatzversuch mit neuen Graphen", loc="left", weight="bold", pad=15)
    right.set(ylabel="Vollständige Änderungen (%)", xlabel="Periodische Folgen im Training")
    right.set_xticks([0, 1, 2], ["Keine", "Nur andere", "Testfolge\nenthalten"])
    for cohort, offset, name, color in [
        ("random", -.19, "Gemischter Test", GREEN),
        ("periodic", .19, "Periodischer Test", RUST),
    ]:
        seeds, fillers = periodic.COHORTS[cohort]
        rates = [rate(periodic.totals(extra, seeds, fillers, 64, g), "before_and_after")
                 for g in ("Random", "Other", "Seen")]
        bars = right.bar([i + offset for i in range(3)], rates, .35, color=color, label=name)
        right.bar_label(bars, [percent(r) for r in rates], color=color, padding=4, fontsize=9.5)
    right.legend(loc="upper left", frameon=False, fontsize=9.6)
    fig.savefig(root / "h70-diversity.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
