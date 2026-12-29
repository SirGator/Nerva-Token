"""Train fixed-graph branches and collect free, two-token outputs on the CPU."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

import dialog_roles
from recovery.experiment import VERSION, run_graph
from recovery.history import Plan, arms
from recovery.tasks import WORLDS


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[18001, 18002, 18003])
    parser.add_argument("--passes", type=int, default=32)
    parser.add_argument("--style", choices=("even", "twin", "late", "paired"), default="twin")
    parser.add_argument("--b-passes", type=int, default=8)
    parser.add_argument("--b-mode", choices=("reset", "continue"), default="reset")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--fixed-ports", action="store_true", help="keep M/N first across all starts")
    parser.add_argument("--test", action="store_true", help="also open the end-point test splits")
    parser.add_argument("--arms", nargs="+", default=["A", "AB", "otherMode", "AB-A"])
    parser.add_argument("--output", default="study.json.gz")
    args = parser.parse_args()
    plan = Plan(args.style, args.passes, args.b_passes, args.epochs, not args.fixed_ports, args.b_mode)
    if (len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms)
            or not set(args.arms) <= set(arms(plan)) or args.epochs < 4):
        parser.error("check seeds, branches and epochs")
    out = args.root / args.output
    if out.exists():
        parser.error(f"output exists: {out}")
    args.root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run_graph, args.root, args.binary, plan, seed, m, args.arms, args.test)
                   for seed, m in product(args.seeds, WORLDS)]
        results = [f.result() for f in futures]
    dialog_roles.write(out, dict(version=VERSION, plan=asdict(plan), seeds=args.seeds, arms=args.arms,
                                 test=args.test, runs=results))


if __name__ == "__main__":
    main()
