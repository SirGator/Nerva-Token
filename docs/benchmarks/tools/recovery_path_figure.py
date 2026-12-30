"""Render the two opposing assignments from the archived, verified one-case trace."""
from argparse import ArgumentParser
from pathlib import Path

import dialog_roles
from recovery.figures import GRID, INK, MUTED, ORANGE, PURPLE, TEAL, grid, header, plt, save
from recovery.tasks import ALPHABET, WORLDS


def stop_margin(scores):
    stop = ALPHABET.index(".")
    return scores[stop] - max(y for i,y in enumerate(scores) if i!=stop)


def plot(data, output):
    m0, left, right, index = data["example"]
    stages = ("A", "AB", "AB-early-unseen", "AB-A", "continueA", "delayed")
    labels = ["Nach A", "Nach B", "Kurze A-Übung", "Erneut A", "A fortgesetzt", "Danach B"]
    raw = {(x["world"],x["stage"]):x for x in data["traces"] if x["intervention"]=="native"}
    first, second = raw[m0,"A"]["questions"]
    q0, q1 = first["case"]["prompt"], second["case"]["prompt"]
    if second["case"]["index"] != index:
        raise ValueError("the illustrated case must be the second query")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), gridspec_kw={"height_ratios":[.85,1.15]})
    fig.subplots_adjust(left=.174, right=.95, top=.79, bottom=.14, wspace=.23, hspace=.70)
    header(fig, "Dasselbe Beispiel scheitert auf zwei Arten",
           f"Start {data['seed']}   ·   Zwei Fragen an dieselben Angaben   {q0}   und   {q1}")
    fig.text(.055, .833, "1   Abstand der beiden Fragen im Kern", weight="bold", fontsize=13)
    fig.text(.055, .475, f"2   Vorsprung vor der stärksten falschen Ausgabe bei {q1}",
             weight="bold", fontsize=13)
    for col, world in enumerate(WORLDS):
        ax, bx = axes[:,col]
        goal = raw[world,"A"]["questions"][1]["case"]["answer"]
        ax.set_title(f"Welt {world}   ·   Ziel für {right} ist {goal}", loc="left", fontsize=11)
        ax.set(ylim=(-.06,1.40), xticks=range(5), yticks=(0,.4,.8,1.2))
        ax.set_xticklabels(["Frage", "1. Buchst.", "2. Buchst.", "Pause 1", "Pause 2"])
        ax.set_yticklabels(["0","0,4","0,8","1,2"])
        grid(ax)
        for t, lab, color, marker in zip(stages[:3], labels, (TEAL, ORANGE, PURPLE), ("o","s","^")):
            ax.plot(range(5),raw[world,t]["separation"][7:12],color=color,lw=2,ms=5,
                    marker=marker,label=lab)
        if col==0:
            ax.set_ylabel("L2-Abstand")
            ax.legend(loc="upper left", frameon=False, fontsize=9, borderaxespad=.2)
        bx.set(ylim=(5.55,-.6), xlim=(-9,25), xticks=range(-5,25,5), yticks=range(6))
        bx.set_yticklabels(labels if col==0 else [""]*6)
        grid(bx, "x")
        bx.axvline(0,color=MUTED,lw=1.2)
        bx.axhline(1.5,color=GRID,lw=1.2)
        for i, stage in enumerate(stages):
            question = raw[world,stage]["questions"][1]
            x,y = question["margin"], stop_margin(question["second"])
            bx.plot([x,y],[i,i], color="#AABFCE", lw=1.6)
            bx.plot(x,i,marker="o",ms=8,color=TEAL,label="Ziffer" if i==0 else None)
            bx.plot(y,i,marker="D",ms=7,color=ORANGE,label="Punkt" if i==0 else None)
            bx.text(25.1,i,question["answer"],fontfamily="DejaVu Sans Mono",fontweight="bold",
                    color=INK if question["answer"]==goal else ORANGE,va="center")
        if col==0:
            bx.legend(loc="upper left",bbox_to_anchor=(0,-.12),ncol=2,frameon=False)
    fig.text(.055,.037,"Ein negativer Vorsprung bedeutet einen Fehler. Die vier unteren Zeilen vergleichen getrennte Lernwege.",
             color=MUTED,fontsize=10)
    save(fig,output)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot(dialog_roles.read(args.archive),args.output)
