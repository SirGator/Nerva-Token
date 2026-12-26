"""Reproduce the mixed-filler H84 Hold diagnostics from the audited archive."""

from math import fsum, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import h84_report as report

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED = "#20334c", "#405875"
FIXED, FITTED = "#234e7c", "#ab4e1f"
RMS, SPREAD = "#00645d", "#774695"
TIMES = (0, *report.TICKS)
CHECK = TIMES.index(16)


def series(rows):
    """Pool equal-sized graph samples, using quadratic means for both RMS measures."""
    data = {field: [] for field in ("old", "fit_old", "new", "fit_new", "rms", "spread")}
    for t in TIMES:
        group = [rows[s, "Mixed", "Hold" if t else "Start", t] for s in report.SEEDS]
        n = sum(r["trials"] for r in group)
        for field in data:
            if field in ("rms", "spread"):
                value = sqrt(fsum(r[field] ** 2 for r in group) / len(group))
                if value <= 0:
                    raise ValueError(f"{field} at {t} is outside the logarithmic range")
            else:
                value = 100 * sum(r[field] for r in group) / n
            data[field].append(value)
    return data


def mark(ax, values, color, offset, scientific=False):
    value = values[CHECK]
    if scientific:
        mantissa, exponent = f"{value:.2e}".split("e")
        label = mantissa.replace(".", ",") + " · 10" + f"$^{{{int(exponent)}}}$"
    else:
        label = f"{value:.2f}".replace(".", ",")
    ax.annotate(label, (CHECK, value), xytext=offset, textcoords="offset points",
                ha="center", va="center", weight="bold", color=color, fontsize=11,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})


def accuracy(ax, data, field):
    ax.set_ylim(18, 115)
    ax.set_yticks([100/3, 50, 75, 100], ["33,33", "50", "75", "100"])
    ax.axhline(100/3, color=MUTED, lw=1.2, ls=":", zorder=1)
    fixed, fitted = data[field], data["fit_" + field]
    ax.plot(fixed, "o-", color=FIXED, ms=10, mfc="white", mew=1.7, lw=2.4,
            label="Fester Lesekopf")
    ax.plot(fitted, "D--", color=FITTED, ms=5, lw=2.1, label="Je Zeitpunkt neu trainiert")
    mark(ax, fixed, FIXED, (0, -15))
    mark(ax, fitted, FITTED, (0, 15))


def activity(ax, data):
    ax.set_yscale("log")
    ax.set_ylim(1e-28, 1e1)
    ax.set_yticks([10.0**p for p in range(0, -26, -5)])
    ax.plot(data["rms"], "o-", color=RMS, ms=7, lw=2.3, label="Ausgänge (RMS)")
    ax.plot(data["spread"], "s--", color=SPREAD, ms=6, lw=2.2, label="Abstand nach altem Wert")
    mark(ax, data["rms"], RMS, (32, 13), scientific=True)
    mark(ax, data["spread"], SPREAD, (-32, -13), scientific=True)


def main():
    data = series(report.read(ROOT / "h84.tsv"))
    plt.rcParams.update({"text.color": INK, "xtick.color": INK, "ytick.color": MUTED,
                         "axes.edgecolor": "#c5d0dc", "font.size": 11.5})
    fig = plt.figure(figsize=(13.2, 5.85))
    fig.text(.017, .926, "Hold nach 64 gemischten Ablenkungen", fontsize=16, weight="bold")
    fig.text(.98, .93, "Keine weitere Eingabe · Spuren lesbar und unverändert · je 9.720 Fälle",
             ha="right", color=MUTED)
    axes = [fig.add_axes([x, .268, width, .473])
            for x, width in ((.068, .222), (.357, .222), (.66, .321))]
    for ax, title in zip(axes, ("Alter Wert richtig (%)", "Letzter Wert richtig (%)",
                               "Aktivität und Abstand (logarithmisch)")):
        ax.set_title(title, fontsize=13.2, fontweight="bold", color=INK, pad=9)
        ax.set(xlim=(-.28, 5.28), xticks=range(len(TIMES)), xticklabels=TIMES)
        ax.get_xticklabels()[CHECK].set_weight("bold")
        ax.set_axisbelow(True)
        ax.axvspan(CHECK - .28, CHECK + .28, color="#eaf0f6", lw=0, zorder=0)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", color="#e1e7ed")
        ax.spines[["top", "left", "right"]].set_visible(False)
    accuracy(axes[0], data, "old")
    accuracy(axes[1], data, "new")
    activity(axes[2], data)
    for ax, center in ((axes[0], .313), (axes[2], .812)):
        fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(center, .852),
                   frameon=False, ncols=2, handlelength=2.1, handletextpad=.5, columnspacing=1.2)
    fig.text(.5, .15, "Schritte seit dem letzten Wert · Messzeitpunkte gleichabständig dargestellt · "
             "Prüfzeitpunkt 16", ha="center", weight="bold")
    fig.text(.017, .087, "Feste Köpfe nutzen eine gemeinsame Normierung über alle Zeiten und beide Ablenkungsarten. "
             "Die Vergleichsköpfe normieren jeden Messpunkt separat.", color=MUTED, fontsize=10.6)
    fig.text(.017, .034, "Zufallsreferenz 33,33 % · Abstand als RMS-Abweichung vom Mittel dreier Verläufe, "
             "deren Eingaben sich nur im alten Wert unterscheiden.", color=MUTED, fontsize=10.6)
    fig.savefig(ROOT / "h84.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
