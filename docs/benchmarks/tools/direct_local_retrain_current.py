"""Exploratory audit on exactly the same blocks as the acute intervention."""
import argparse
from pathlib import Path
from statistics import mean

import direct_local_current as current
import direct_local_retrain as retrain

ROOT = retrain.ROOT / "current"


def same_intervention(row, a, b):
    for k in ("loss", "hits", "changes"):
        if row[a+"_"+k] != row[b+"_"+k]:
            raise ValueError(f"{a} and {b} disagree without any I contact")


def report(directory):
    data = current.audit(directory, root=retrain.ROOT, tasks=retrain.TASKS)
    both = current.audit(current.ROOT)["both"]
    if [r for r in both if int(r["seed"]) == retrain.REPLAY[0]] != data["both"]:
        raise ValueError("the replicated checkpoint did not yield identical CPU decisions")
    data["both"] = both
    for a in ("prune-i","refill-e"):
        for r in data[a]:
            if int(r["inhibitory"]) != 0 or float(r["ip"]) != 0 or float(r["in"]) != 0:
                raise ValueError("I current without I contact")
            for action in ("drop_ip", "drop_in", "drop_i", "stream_i"):
                same_intervention(r,action,"live")
            same_intervention(r,"drop_en","drop_reversed")
    for a,rows in data.items():
        print(a)
        current.summarize(rows)
        diffs = {}
        for seed in retrain.SEEDS:
            def at(records,action):
                return current.cost([r for r in records if int(r["seed"]) == seed],action)
            diffs[seed] = at(rows,"live") - at(both,"live")
        print("retrained minus both",mean(diffs.values()),"by graph",retrain.lib.fmt(diffs.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books",type=Path,default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--models",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-dir", type=Path)
    group.add_argument("--report", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.export_dir:
        if not args.models:
            parser.error("--models is required for measurement")
        current.collect(args.export_dir,args.books,args.models,args.jobs,root=retrain.ROOT,tasks=retrain.TASKS)
    report(args.export_dir or args.report)
