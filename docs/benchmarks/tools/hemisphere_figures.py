"""Plot measured response times and the selected two-edge intervention from raw CPU paths."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb

import dialog_roles
from hemisphere_audit import verify
from hemisphere_paths import DELAY, EPSILON, propagation, rings
from hemisphere_relay import locate, report
from recovery.figures import BLUE, INK, MUTED, ORANGE, TEAL, grid, header, plt, save


def reach(graphs,data):
    entry, = [r for r in rings(graphs) if (r["h"],r["b"])==(16,3)]
    trials, = [r["series"] for r in data["trials"] if r["model"]==entry["model"]]
    scenarios = [("intact","Beide Wege offen",TEAL),
                 ("without-feedback","Nur Brücken",BLUE),
                 ("without-bridges","Nur Rückwege",ORANGE),
                 ("without-both","Beide Wege gesperrt",MUTED)]
    fig, axes = plt.subplots(2,4,figsize=(13,8.2),height_ratios=[1.,.85])
    fig.subplots_adjust(left=.075,right=.965,top=.765,bottom=.15,wspace=.31,hspace=.41)
    header(fig,"Wie schnell erreicht ein Impuls andere Hemisphären?",
           "16 Gruppen   ·   3 Brücken je Zielzelle   ·   69 Rückkontakte von Ausgängen zum Kern   ·   untrainierter Start 19080")
    for col,(k,label,color) in enumerate(scenarios):
        mat,paths = propagation(entry,k,trials[k])
        ax = axes[0,col]
        ax.set_title(label,fontsize=12,color=color,pad=12)
        # One matrix cell per directed pair. Highlight tiny responses separately.
        rgb = np.ones((16,16,3))
        rgb[:,:] = to_rgb("#eef2f6")
        rgb[mat[:,:,2]>0] = to_rgb("#a3b3c0")
        rgb[mat[:,:,2]>EPSILON] = to_rgb(color)
        rgb[np.arange(16),np.arange(16)] = to_rgb("white")
        ax.imshow(rgb,interpolation="nearest")
        ax.set_xticks([0,5,10,15])
        ax.set_yticks([0,5,10,15])
        ax.set_xlabel("Zielgruppe",fontsize=10)
        if not col:
            ax.set_ylabel("Impulsgruppe",fontsize=10)
        ax.tick_params(labelsize=9)
        ax = axes[1,col]
        outside = ~np.eye(16,dtype=bool)
        n = (mat[outside]>EPSILON).sum(axis=0)
        ticks = np.arange(DELAY)
        ax.plot(ticks,paths[outside].sum(axis=0),color=MUTED,lw=2,ls=(0,(3,3)))
        ax.plot(ticks,n,color=color,lw=2,marker="o",ms=5)
        for t,y in enumerate(n):
            tx = t-.18 if col in (0,2) and t==1 else t+.16 if col in (0,2) and t==2 else t
            ax.text(tx,y+17 if y<190 else y-34,str(y),ha="center",fontsize=9,color=INK,
                    bbox=dict(facecolor="white",edgecolor="none",pad=.35))
        ax.set(ylim=(-12,255),xlim=(-.28,5.28),xticks=ticks,yticks=[0,60,120,180,240])
        if not col:
            ax.set_ylabel("Gruppenpaare",fontsize=10)
        ax.tick_params(labelsize=9)
        grid(ax)
    fig.text(.075,.818,"Nach zwei Takten     •     Farbe zeigt Änderung über 0,000001     •     Grau zeigt kleinere Änderungen     •     Hellgrau zeigt keine",
             fontsize=10,color=MUTED)
    fig.text(.52,.086,"Takte seit dem Impuls",ha="center",fontsize=11,color=INK)
    fig.text(.075,.036,"Punkte zählen die Paare über der Schwelle von insgesamt 240. Die gestrichelte Linie zählt bis zum jeweiligen Takt erreichbare Paare.",
             fontsize=10,color=MUTED)
    return fig


def relay(graphs,paths,data):
    entry,base = locate(graphs,paths)
    rows = list(report(data,entry,base))
    controls = {(p,d,tuple(mask)):change*1e6 for p,d,mask,_,_,change in rows}
    curve = [(d,x,y) for p,d,mask,x,y,_ in rows if not mask and p==23]
    fig, (left,right) = plt.subplots(1,2,figsize=(12.8,6.1),gridspec_kw={"width_ratios":[1.,.88]})
    fig.subplots_adjust(left=.088,right=.95,top=.71,bottom=.235,wspace=.66)
    header(fig,"Ein vorhandener Weg kann stumm bleiben",
           "Einzelfall   ·   16 Gruppen ohne direkte Brücken   ·   hemmende Zelle 65 → Ausgang 23 → Zelle 129")
    fig.text(.062,.777,"1 Takt später   ·   Ausgang 23",weight="bold",fontsize=12)
    fig.text(.55,.777,"2 Takte später   ·   Zielzelle 129",weight="bold",fontsize=12)
    x = np.arange(len(curve))
    for idx,lab,c,shape in [(1,"Ohne Gruppenimpuls",BLUE,"o"),(2,"Mit Gruppenimpuls",ORANGE,"s")]:
        left.plot(x,[point[idx]*1000 for point in curve],marker=shape,color=c,label=lab,lw=2,ms=5)
    left.axhline(0,color=INK,ls=(0,(3,3)),lw=1)
    left.set_xticks(x,[f"{d:g}".replace(".",",") for d,_,_ in curve],fontsize=9)
    left.set_ylabel("Aktivität × 1.000",fontsize=10)
    left.set_xlabel("Zusatzstrom auf Ausgang 23 in Messreihenfolge",fontsize=10,labelpad=9)
    left.legend(loc="upper left",frameon=False,fontsize=9.5)
    grid(left)
    settings = [("Ohne Zusatzstrom",23,0,()),("Zusatz an 23",23,.05,()),
                ("Kontakt 4025 gesperrt",23,.05,(4025,)),("Kontakt 555 gesperrt",23,.05,(555,)),
                ("Kontakt 553 gesperrt",23,.05,(553,)),("Zusatz an 24",24,.05,())]
    for i,(_,p,d,m) in enumerate(settings):
        v = controls[p,d,m]
        right.hlines(i,0,v,color=TEAL,lw=2.3)
        right.scatter(v,i,s=36,color=TEAL if v else MUTED,zorder=3)
        right.text(v+.26,i,f"{v:.2f}".replace(".",",") if v else "0",
                   fontsize=10,va="center",color=INK,bbox=dict(facecolor="white",edgecolor="none",pad=1.5))
    right.set_yticks(range(len(settings)),[x[0] for x in settings],fontsize=9.5)
    right.set(xlim=(-4.5,.6),ylim=(5.5,-.5),xticks=[-4,-3,-2,-1,0])
    right.set_xlabel("Aktivitätsdifferenz × 1.000.000",fontsize=10,labelpad=9)
    grid(right,axis="x")
    fig.text(.06,.099,"Rechts beträgt der Zusatzstrom 0,05 in beiden Kopien, außer in der ersten Zeile. Die Sperren gelten bei Zusatz an 23.",color=MUTED,fontsize=10)
    fig.text(.06,.052,"Gezeigt wird die Wirkung des Impulses auf Gruppe 1. Kontakt 553 führt vom selben Ausgang zu einer anderen Zielgruppe.",color=MUTED,fontsize=10)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--format",choices=("svg","png"),default="svg")
    args = parser.parse_args()
    base = args.folder
    graphs,paths,case = [dialog_roles.read(base/f"{k}-19080.json.gz") for k in ("graphs","paths","relay")]
    verify(graphs)
    for name,fig in (("transfer",reach(graphs,paths)),("relay",relay(graphs,paths,case))):
        save(fig,base/f"{name}.{args.format}")


if __name__=="__main__":
    main()
