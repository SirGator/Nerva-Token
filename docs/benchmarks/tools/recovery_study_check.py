"""Verify branch timing, hashes, targets and raw answers. Expand selected rows as JSON Lines."""
from argparse import ArgumentParser
import json
from pathlib import Path

from recovery.metrics import transitions
from recovery.records import expand, read, series
from recovery_pilot_report import TESTS


def summary(plan, data, all_points):
    print("seed branch panel epoch", *TESTS, "  (groups, individual rate)")
    for seed, row in data.items():
        for name, pair in row.items():
            for key in pair["12"]["observations"]:
                for i, scores in series(pair, key).items():
                    if all_points or i == plan.epochs:
                        print(seed, name, key, i,
                              *(f"{sum(scores[t].groups.values())}/{len(scores[t].groups)}"
                                f"({scores[t].mean(individual=True):.1%})" for t in TESTS))
        for name in ("AB", "otherMode", "refresh"):
            if name in row:
                trajectory = series(row[name], "A/valid")
                print("  retained/lost/gained/missed", name)
                for test in TESTS:
                    for unit in ("groups", "items"):
                        a, b = [getattr(trajectory[i][test], unit) for i in (0, plan.epochs)]
                        t = transitions(a, b)
                        print(" ", test, unit, t.retained, t.lost, t.gained, t.missed)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--deep", action="store_true", help="regenerate and hash every lesson")
    parser.add_argument("--all", action="store_true", help="include all observation points")
    parser.add_argument("--expand", type=Path, help="write each observation to a new JSONL file")
    parser.add_argument("--revision", help="revision of the experiment, required for --expand")
    parser.add_argument("--experiment", help="protocol identifier, required for --expand")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm")
    args = parser.parse_args()
    plan, table = read(args.files, deep=args.deep, seeds=None if args.seed is None else [args.seed])
    data = {s: {k: v for k, v in row.items() if not args.arm or args.arm == k}
            for s, row in table.items() if args.seed is None or s == args.seed}
    if not data or not all(data.values()):
        parser.error("no such seed or branch")
    if args.expand:
        if not (args.revision and args.experiment):
            parser.error("specify --revision and --experiment")
        with args.expand.open("x") as f:
            for row in data.values():
                for pair in row.values():
                    for r in pair.values():
                        for obs in expand(r, experiment=args.experiment, revision=args.revision):
                            print(json.dumps(obs, ensure_ascii=False, allow_nan=False), file=f)
    else:
        summary(plan, data, args.all)


if __name__ == "__main__":
    main()
