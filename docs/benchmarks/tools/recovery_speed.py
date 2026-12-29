"""Audit the early time grid and calculate the two-clock development comparison."""
from argparse import ArgumentParser
from pathlib import Path

from recovery.confirmation import SOURCES, learn, specificity
from recovery.history import SHORT
from recovery.records import read


def speed(row):
    records = {}
    for src in SOURCES:
        for task in SHORT:
            k = f"{src}-early-{task}"
            original = row[f"{src}-{task}"]
            for m,r in row[k].items():
                if any(r[x] != original[m][x] for x in ("train","source","final")):
                    raise ValueError(f"{k}: different graph under resampling")
                for i,j in [(0,0),(7,1),(9,2),(10,3),(11,4),(12,5),(13,6),(14,8),(15,12),(16,16)]:
                    if r["exports"][i]!=original[m]["exports"][j]:
                        raise ValueError(f"{k}: checkpoint mismatch")
            records[src,task] = learn(row[k],"new-rule")
    return records


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("files",type=Path,nargs="+")
    args = parser.parse_args()
    _,table = read(args.files,seeds=[18001])
    obs=speed(table[18001])
    print("history lesson start T confirmed end complete AUC complete_AUC")
    for (src,task),d in obs.items():
        print(src,task,f"{d.start:.3f}",d.examples,d.observed,
              *(f"{v:.3f}" for v in (d.end,d.groups,d.auc,d.group_auc)))
    print("specificity",specificity(obs))


if __name__=="__main__":
    main()
