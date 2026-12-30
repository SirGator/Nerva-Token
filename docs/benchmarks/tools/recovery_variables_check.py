"""Regenerate the assignment pilot's lessons and assess acquisition on validation alone."""
from argparse import ArgumentParser
import json
from pathlib import Path

from recovery.compile import compare, costs, totals
from recovery.confirmation import acquired, b_learned, lost
from recovery.records import expand
from recovery.tasks import WORLDS
from recovery.variable_records import read_block, series
from recovery.variables import Program
from recovery_variables import ARMS, DEVELOPMENT, PLAN


def validation(row):
    end = PLAN.epochs
    a = series(row["A"], "A/valid")
    later = series(row["AB"], "A/valid")
    b = series(row["AB"], "B/valid")
    if a[end] != later[0]:
        raise ValueError("changed assignment responses without training")
    return dict(acquired=acquired(a[end]), learned_b=b_learned(b[end]),
                loss=lost(a[end]["new-rule"], later[end]["new-rule"]), before=totals(a[end]),
                after=totals(later[end]), b=totals(b[end]), changes=compare(a[end], later[end]),
                learning=[totals(t) for t in a.values()],
                interference=[totals(t) for t in later.values()], costs=costs(row,{}))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--cases", type=int, choices=DEVELOPMENT, help="expand a single pilot start")
    parser.add_argument("--arm", choices=ARMS, default="A")
    parser.add_argument("--world", choices=WORLDS, default="12")
    args = parser.parse_args()
    rows = read_block(args.archive, PLAN, DEVELOPMENT, ARMS, test=False, deep=args.deep)
    if args.cases:
        record = rows[args.cases][args.arm][args.world]
        for case in expand(record,experiment="variables-development",revision="ae583f6",world_type=Program):
            print(json.dumps(case,allow_nan=False))
        return
    for seed, row in rows.items():
        result = validation(row)
        if args.all:
            print(json.dumps(dict(seed=seed, **result), allow_nan=False))
        else:
            print(seed, result["acquired"], result["learned_b"], result["loss"])
            for state in ("before","after","b"):
                print(state, result[state])


if __name__ == "__main__":
    main()
