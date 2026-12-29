"""Audit probe targets, compare transfer of the frozen readout, and recover all dose curves."""
from argparse import ArgumentParser
import json
from pathlib import Path

from recovery.assessment import read_diagnostics
from recovery.diagnostic_scores import dose_curves, signals, final_scores


def records(row):
    if "robustness" in row:
        for record in dose_curves(row["robustness"]):
            yield dict(metric="dose",**record)
    if "signals" in row:
        for record in signals(row["signals"]):
            yield dict(metric="signals",**record)
    if "final" in row:
        for name in row["final"]["12"]["observations"]:
            for task,s in final_scores(row["final"],name).items():
                yield dict(metric="final",task=task,source=name,correct=sum(s.items.values()),
                           total=len(s.items),complete=sum(s.groups.values()),pairs=len(s.groups))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("files",type=Path,nargs="+")
    parser.add_argument("--all",action="store_true",help="include every task and all raw transition counts")
    parser.add_argument("--task",default="new-rule")
    args = parser.parse_args()
    for seed, row in read_diagnostics(args.files).items():
        for r in records(row):
            if args.all or r["task"]==args.task:
                if not args.all:
                    r.pop("transitions",None)
                print(json.dumps(dict(seed=seed,**r),allow_nan=False))


if __name__=="__main__":
    main()
