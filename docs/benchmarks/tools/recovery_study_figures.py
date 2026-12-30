"""Plot fixed comparisons with equal weight per start and pointwise descriptive intervals."""
from argparse import ArgumentParser
from math import isfinite, sqrt
from pathlib import Path

from recovery.confirmation import SOURCES
from recovery.figures import BLUE, MUTED, ORANGE, PURPLE, TEAL, grid, header, plt, save
from recovery.intervals import estimate
from recovery_compile import joined

TESTS = [("fact","Fakten",BLUE), ("rule","Regel",ORANGE), ("new-rule","Regel auf neuen Namen",TEAL)]
HISTORY = {"AB":"Nach A und B", "priorB":"Nach A′ und B",
           "onlyB":"Nur B", "fresh":"Frisches Netz"}
QUICK = [("old","Alte Zuordnung, geübte Namen",MUTED),
         ("untrained","Neue Zuordnung, neue Namen",ORANGE),
         ("unseen","Alte Zuordnung, neue Namen",TEAL)]
FULL = [("A","Frisch",BLUE), ("onlyB-A","Nur B",MUTED), ("priorB-A","A′ und B",PURPLE),
        ("continueA","A und B, fortgesetzt",ORANGE), ("AB-A","A und B, Neustart der Lernphasen",TEAL)]
DOSES = [("edges","Gesperrte Kontakte"), ("pulse","Strombetrag an acht Zellen"),
         ("bias-up","Gate-Bias erhöhen"), ("bias-down","Gate-Bias senken"),
         ("targeted","Ausgewählte Zellen"), ("matched","Vergleichszellen")]


def axis(ax, title, *, goal=None):
    ax.set_title(title, fontsize=11, loc="left", pad=10)
    ax.set_ylim(-3,104)
    ax.set_yticks(range(0,101,25))
    ax.set_yticklabels([f"{y} %" for y in range(0,101,25)],fontsize=9)
    ax.tick_params(axis="x", labelsize=9)
    grid(ax)
    if goal is not None:
        ax.axhline(goal, ls=(0,(3,3)), lw=1, color=MUTED)


def curve(ax, steps, values, label, color, shape, *, band=True):
    if (not values or not len(steps) or not all(map(isfinite,steps))
            or any(t<=s for s,t in zip(steps,steps[1:]))
            or any(len(row)!=len(steps) for row in values.values())):
        raise ValueError("unmatched trajectory")
    eligible = {s for s,v in values.items() if v[0] is not None}
    means, lo, hi = [], [], []
    for i in range(len(steps)):
        data = {s:v[i] for s,v in values.items()}
        if any(v is not None and not 0<=v<=1 for v in data.values()):
            raise ValueError("invalid fraction")
        if {s for s,v in data.items() if v is not None}!=eligible:
            raise ValueError("changing risk sets within a curve")
        if band:
            p = estimate(data)
        else:
            p = dict(mean=sum(data[s] for s in sorted(eligible))/len(eligible) if eligible else None,
                     interval=None)
        missing = float("nan")
        means.append(100*p["mean"] if p["mean"] is not None else missing)
        low, high = p["interval"] or (missing, missing)
        lo.append(100*low)
        hi.append(100*high)
    if band:
        ax.fill_between(steps,lo,hi,color=color,alpha=.10,lw=0)
    ax.plot(steps,means,color=color,marker=("o","s","^","d","v")[shape],markersize=3.5,
            lw=1.8,ls=("-","--","-","-.", "-")[shape],label=label)
    return len(eligible)


def legend(fig, ax, *, y=.84, cols=3):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=cols,loc="center left",frameon=False,
               bbox_to_anchor=(.045,y),fontsize=10,columnspacing=2)


def footer(fig, text):
    fig.text(.055,.041,text,fontsize=9.5,color=MUTED)


def retention(rows):
    fig, axes = plt.subplots(1,2,figsize=(12,6.1))
    fig.subplots_adjust(left=.095,right=.965,top=.69,bottom=.245,wspace=.25)
    header(fig,"Wie viel von A bleibt beim Lernen von B erhalten?",
           f"Validierung   ·   {len(rows)} Starts   ·   Nenner sind die jeweils vor B richtigen Fälle",y=.96)
    legend_y = .795
    for ax, unit, label in zip(axes, ("items","groups"), ("Einzelantworten","Vollständige Gruppen")):
        axis(ax,label)
        for t in (512,1024):
            ax.axvline(t,ls=":",color=MUTED,lw=1)
        n = []
        steps = list(range(0,2049,128))
        for i,(task,lab,col) in enumerate(TESTS):
            data = {s:[t[task][unit]["rate"] for t in r["interference"]] for s,r in rows.items()}
            n.append(curve(ax, steps, data, lab, col, i))
        ax.set_xticks(range(0,2049,512))
        ax.set_xlabel("Updates mit B", fontsize=10)
        ax.text(0,-.295,"Starts mit Ausgangstreffern in Legendenfolge   " + " / ".join(map(str,n)),
                transform=ax.transAxes,fontsize=9,color=MUTED)
    legend(fig,axes[0],y=legend_y)
    footer(fig,"Bänder zeigen punktweise 95-%-Intervalle über Starts. Senkrechte Linien markieren den Wechsel der Lernphase.")
    return fig


def short(rows, unit, *, variables=False):
    fig, axes = plt.subplots(2,2,figsize=(12.5,8.5))
    fig.subplots_adjust(left=.10,right=.96,top=.765,bottom=.145,wspace=.24,hspace=.46)
    label = "Einzelantworten" if unit=="items" else "vollständige Gruppen"
    threshold = 90 if unit=="items" else 25
    form = "Zuweisungen" if variables else "Erste Aufgabenform"
    header(fig, "Kurze Regelübung nach vier verschiedenen Lerngeschichten",
           f"{form}   ·   Regel auf weiteren, ungeübten Namen   ·   {label}   ·   {len(rows)} Starts auf Validierung")
    for ax, source in zip(axes.flat, SOURCES, strict=True):
        axis(ax,HISTORY[source],goal=threshold)
        for i,(lesson,lab,col) in enumerate(QUICK):
            samples = {s:r["short"][source][lesson] for s,r in rows.items()}
            steps = samples[min(samples)]["exposures"]
            if any(d["exposures"]!=steps for d in samples.values()):
                raise ValueError("inconsistent observation intervals")
            curve(ax, [sqrt(t) for t in steps], {s:d["curves"][unit] for s,d in samples.items()},
                  lab, col, i)
        ticks = [0,192,768,3072,6144,9216,12288]
        ax.set_xticks([sqrt(t) for t in ticks],labels=[f"{t:,}".replace(",",".") for t in ticks])
    legend(fig,axes[0,0],y=.848)
    fig.text(.53,.079,"Bisherige Übungsbeispiele auf einer Wurzelskala",fontsize=10,color=MUTED,ha="center")
    footer(fig,f"Bänder zeigen punktweise 95-%-Intervalle. Die Linie bei {threshold} % ist eine der beiden gemeinsam nötigen Schwellen pro Start.")
    return fig


def full(rows):
    fig, axes = plt.subplots(2,2,figsize=(12.5,8.5))
    fig.subplots_adjust(left=.10,right=.96,top=.75,bottom=.145,wspace=.24,hspace=.46)
    header(fig,"Erstlernen und erneutes Lernen mit derselben vollständigen A-Übung",
           f"Validierung   ·   {len(rows)} Starts   ·   Jede Kurve zeigt das Mittel einer festgelegten Vorbehandlung")
    panels = (("fact","items","Fakten"),("rule","items","Regel auf bekannten Namen"),
              ("new-rule","items","Regel auf neuen Namen"),("new-rule","groups","Vollständige Gruppen auf neuen Namen"))
    for ax, (task, unit, label) in zip(axes.flat, panels, strict=True):
        axis(ax,label,goal=90 if unit=="items" else 25)
        for i,(name,lab,col) in enumerate(FULL):
            data = {s:r["long"][name][task] for s,r in rows.items()}
            steps = data[min(data)]["exposures"]
            if any(d["exposures"]!=steps for d in data.values()):
                raise ValueError("unmatched exposures")
            curve(ax, steps, {s:d["curves"][unit] for s,d in data.items()}, lab, col, i, band=False)
        ticks = steps[::4]
        ax.set_xticks(ticks, labels=[f"{t:,}".replace(",",".") for t in ticks])
    legend(fig,axes[0,0],y=.848,cols=5)
    fig.text(.53,.079,"Bisherige A-Beispiele im aktuellen Abschnitt",fontsize=10,color=MUTED,ha="center")
    footer(fig,"Fortsetzung behält Optimierer und Lernphase. Alle anderen Zweige beginnen den Abschnitt mit einem neuen Optimierer.")
    return fig


def robustness(rows, phase, unit):
    fig, axes = plt.subplots(2,3,figsize=(13,8.5))
    fig.subplots_adjust(left=.09,right=.96,top=.765,bottom=.145,wspace=.34,hspace=.5)
    period = "nach A" if phase=="A" else "nach B"
    what = "Einzelantworten" if unit=="items" else "vollständige Gruppen"
    header(fig,"Welche früheren Treffer überstehen eine Störung?",
           f"Eingefrorene Kopien {period}   ·   {what} von Aufgabe A auf dem Test   ·   {len(rows)} Starts")
    lookup = {s:{(x["kind"],x["task"]): x for x in r["probes"]
                 if x["metric"]=="dose" and x["source"]==phase and x["unit"]==unit}
              for s,r in rows.items()}
    cohorts = {}
    for ax,(kind,title) in zip(axes.flat,DOSES,strict=True):
        axis(ax,title)
        for i,(task,lab,col) in enumerate(TESTS):
            data = {s:r[kind,task] for s,r in lookup.items()}
            steps = data[min(data)]["doses"]
            if any(d["doses"]!=steps for d in data.values()):
                raise ValueError("unmatched doses")
            cohort = {s for s,r in data.items() if r["values"][0] is not None}
            if cohorts.setdefault(task,cohort)!=cohort:
                raise ValueError("different baseline starts across interventions")
            line = f"{lab}   (n = {len(cohort)})"
            curve(ax, range(len(steps)), {s:d["values"] for s,d in data.items()}, line, col, i)
        ax.set_xticks(range(len(steps)), labels=[str(v).replace(".",",") for v in steps])
        ax.tick_params(axis="x",labelsize=8.5)
    legend(fig,axes[0,0],y=.848)
    fig.text(.055,.078,"n zählt Starts mit Ausgangstreffern. Bei n = 0 entfällt die Kurve. "
             "Ab zwei Starts zeigen Bänder punktweise 95-%-Intervalle.",color=MUTED,fontsize=10)
    footer(fig,"Dosen in Messreihenfolge. Gleich breite Abstände zwischen Messungen entsprechen unterschiedlich großen Schritten.")
    return fig


def integer(value):
    return f"{value:,.0f}".replace(",",".").replace("-", "−")


def signed(value, precision=1):
    return f"{value:+.{precision}f}".replace(".",",").replace("-", "−") if precision else (
        ("+" if value > 0 else "") + integer(value))


def contrasts(rows, *, variables=False):
    """Show every enrolled start with the two relevant scales and uncertainty over starts."""
    seeds = sorted(rows)
    if len(seeds) < 2:
        raise ValueError("need multiple starts for comparison intervals")
    fig, axes = plt.subplots(1,2,figsize=(12,9.3),sharey=True)
    fig.subplots_adjust(left=.113,right=.96,top=.785,bottom=.18,wspace=.22)
    form = "Zuweisungen" if variables else "Erste Aufgabenform"
    header(fig, "Erhalt und Wiederlernvorsprung je Start",
           f"{form}   ·   {len(rows)} unabhängige Starts   ·   Jeder Punkt umfasst beide Lernwelten")
    specs = [("d1","items",100,10,"D1   Erhalt der Regel gegenüber Fakten", "Prozentpunkte", BLUE),
             ("d2","wait",1,1536,"D2   Spezifische Ersparnis durch A", "Beispiele", TEAL)]
    eligible = [r["eligible"]["acquired"] and r["eligible"]["learned_b"]
                for r in (rows[s] for s in seeds)]
    for ax, (key,field,mult,bound,title,unit,color) in zip(axes,specs,strict=True):
        vals = {s:rows[s][key][field] for s in seeds}
        est = estimate(vals,coverage=.975)
        if est["interval"] is None:
            raise ValueError("need two defined contrasts")
        lo,hi = [mult*x for x in est["interval"]]
        point = mult*est["mean"]
        xmax = max(2*bound,max(abs(v*mult) for v in vals.values() if v is not None))
        step = 5 if key == "d1" else 768
        while step*3 < xmax:
            step *= 2
        extent = (int(xmax / step) + (xmax % step != 0)) * step
        ax.set_xlim(-extent*1.065,extent*1.065)
        ax.set_xticks(range(-extent,extent+1,step),labels=[integer(x) for x in range(-extent,extent+1,step)])
        ax.set_xlabel(unit, fontsize=10,labelpad=9)
        ax.tick_params(axis="both",labelsize=9)
        ax.set_ylim(len(seeds)-.3,-2.1)
        ax.set_yticks([-1.45,*range(len(seeds))],labels=["Mittel",*map(str,seeds)])
        ax.set_title(title, fontsize=11,loc="left",pad=33)
        ax.axvspan(-bound,bound,color="#EDF2F5")
        ax.axvline(0,color=MUTED,lw=1)
        ax.axhline(-.71,color="#B6C7D1",lw=1)
        grid(ax)
        p = 1 if key=="d1" else 0
        text = f'{signed(point,p)}   [{signed(lo,p)} bis {signed(hi,p)}]    ·    n = {est["n"]}'
        ax.text(0,1.022,text,transform=ax.transAxes,fontsize=10,color=color,weight="bold")
        ax.plot([lo,hi],[-1.45,-1.45],lw=3,color=color,solid_capstyle="round")
        ax.scatter([point],[-1.45],color=color,s=52,marker="D",edgecolors="white",linewidths=.8,zorder=3)
        for i,s in enumerate(seeds):
            if vals[s] is None:
                ax.text(.95,i,"offen",ha="right",va="center",fontsize=9,color=MUTED,
                        transform=ax.get_yaxis_transform(),bbox=dict(facecolor="white",edgecolor="none",pad=1))
            else:
                x = vals[s]*mult
                ax.plot([0,x],[i,i],color=color,alpha=.4,lw=1.6)
                ax.scatter([x],[i],s=32,facecolor=color if eligible[i] else "white",
                           edgecolor=color,linewidth=1.25,zorder=3)
    fig.text(.055,.085,"Gefüllte Kreise erfüllen die Lernziele für A und B. Leere Kreise gehen ebenfalls in die Auswertung ein.",
             color=MUTED,fontsize=10)
    footer(fig,"Rauten mit 97,5-%-Intervallen über Starts. Grau markiert die Bereiche von ±10 Punkten und ±1.536 Beispielen.")
    return fig


PLOTS = {"contrasts":contrasts, "retention": retention, "short-items":lambda rows:short(rows,"items"),
         "short-groups":lambda rows:short(rows,"groups"), "full":full,
         "dose-a":lambda rows:robustness(rows,"A","items"),
         "dose-ab":lambda rows:robustness(rows,"AB","items"),
         "dose-groups":lambda rows:robustness(rows,"A","groups"),
         "dose-ab-groups":lambda rows:robustness(rows,"AB","groups")}

ASSIGNMENTS = {"contrasts":lambda rows:contrasts(rows,variables=True),
               "short-items":lambda rows:short(rows,"items",variables=True),
               "short-groups":lambda rows:short(rows,"groups",variables=True)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--format", choices=("svg","png"), default="svg")
    parser.add_argument("--plots", choices=tuple(PLOTS), nargs="+")
    parser.add_argument("--variables", action="store_true")
    args = parser.parse_args()
    if args.variables:
        from recovery_assignment_compile import joined as replication
        plots = ASSIGNMENTS
        load = replication
    else:
        plots = PLOTS
        load = joined
    if args.plots and not set(args.plots) <= plots.keys():
        parser.error("the variable study supports contrasts, short-items and short-groups")
    rows = load(args.folder, raw=args.folder)
    args.output.mkdir(parents=True,exist_ok=True)
    for name in args.plots or plots:
        save(plots[name](rows), args.output/f"{name}.{args.format}")


if __name__=="__main__":
    main()
