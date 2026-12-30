"""Show both prespecified directions on the same scale, in the same start order."""
from math import ceil

from recovery.figures import GRID, INK, MUTED, ORANGE, TEAL, grid, header, plt, save
from recovery.paired_cells import CONFIRM


def figure(data):
    main = data["report"]
    points = {int(k):v for k, v in main["by_start"].items()}
    if set(points) != set(CONFIRM):
        raise ValueError("the cell figure needs the sixteen independent starts")
    limit = max(abs(v) for row in points.values() for v in row.values())
    bound = max(20, 10*ceil(limit*10))
    spacing = 20 if bound >= 50 else 10
    ticks = range(-(bound//spacing)*spacing, bound+1, spacing)
    fig, axes = plt.subplots(1, 2, figsize=(12, 8.8))
    fig.subplots_adjust(left=.105, right=.97, top=.805, bottom=.175, wspace=.23)
    header(fig, "Zwei Zellen im Vergleich bei gleichen Zielzellen",
           "Ein Punkt je unabhängiger Startfamilie   ·   Test nach A   ·   Beide Antwortzeichen müssen stimmen")
    labels = [str(n) for n in CONFIRM] + ["Mittel"]
    for ax, task, color, title in (
            (axes[0], "new-rule", TEAL, "Regel auf neuen Namen   ·   f minus r"),
            (axes[1], "fact", ORANGE, "Fakt auf bekannten Namen   ·   r minus f")):
        ax.set_title(title, fontsize=12, loc="left", pad=15)
        ax.set_xlim(-bound-3, bound+3)
        ax.set_ylim(len(labels)-.4, -.7)
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(labelsize=9.5)
        ax.set_xlabel("Unterschied in Prozentpunkten", fontsize=10, labelpad=9)
        grid(ax, "x")
        ax.axvline(0, color=INK, lw=1.2)
        ax.axvline(10, color=color, lw=1.1, ls=(0, (3, 3)))
        for j, seed in enumerate(CONFIRM):
            v = 100*points[seed][task]
            ax.hlines(j, 0, v, color=color, lw=1.8, alpha=.56)
            ax.scatter(v, j, s=40, color=color, zorder=3)
        ax.axhline(15.5, color=GRID, lw=1.1)
        result = main["primary"][task]
        lower, upper = [100*v for v in result["interval"]]
        ax.hlines(16, lower, upper, color=INK, lw=2.3)
        ax.scatter(100*result["mean"], 16, s=67, marker="D", color=INK, zorder=3)
        ax.get_yticklabels()[-1].set_color(INK)
        ax.get_yticklabels()[-1].set_weight("bold")
    fig.text(.055, .074, "Positive Werte bedeuten eine stärkere Einbuße für die Regel bei Sperre von r "
             "und für den Fakt bei Sperre von f.", color=MUTED, fontsize=10)
    fig.text(.055, .042, "Die gestrichelte Linie markiert +10 Punkte. Der Balken am Mittelwert zeigt "
             "das 97,5-%-Intervall über Startfamilien.", color=MUTED, fontsize=10)
    return fig


def render(result, path):
    save(figure(result), path)
