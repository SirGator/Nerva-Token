"""How do item hits distribute within previously complete groups and minimal contrasts?"""
from argparse import ArgumentParser
import json
from pathlib import Path

from recovery.confirmation import PLAN
from recovery.patterns import components, matched_groups, pattern_changes, responses
from recovery.records import read, series
from recovery_compile import FIRST

STAGES = ("AB", "otherMode", "AA", "outside", "flipR", "flipF", "refresh",
          "refreshBlock", "AB-A", "continueA", "delayed", "AB-early-unseen")


def per_start(row):
    ca = series(row["A"], "A/test")[PLAN.epochs]
    original = responses(row["A"])
    for stage in STAGES:
        current = series(row[stage], "A/test")[PLAN.epochs]
        raw = responses(row[stage])
        for task in ca:
            result = dict(stage=stage, task=task, **matched_groups(ca[task], current[task]))
            result["components"] = components(original[task], raw[task])
            if task in ("new-rule","rule"):
                result["contrasts"] = pattern_changes(ca[task], current[task])
            yield result


def records(folder, starts=FIRST):
    for start in starts:
        plan, rows = read([folder / f"study-{start}.json.gz"])
        if plan != PLAN or tuple(rows) != tuple(range(start, start+3)):
            raise ValueError("unexpected block")
        for seed, row in rows.items():
            for record in per_start(row):
                yield dict(seed=seed, **record)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--starts", type=int, nargs="+", choices=FIRST, default=FIRST)
    args = parser.parse_args()
    if len(set(args.starts)) != len(args.starts):
        parser.error("duplicate block")
    for record in records(args.folder, args.starts):
        print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
