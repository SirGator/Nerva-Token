"""Development only. Train the variable grammar on independent starts without opening its tests."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

import dialog_roles
from recovery.experiment import VERSION, run_graph
from recovery.tasks import WORLDS
from recovery.variables import VariablePlan

DEVELOPMENT = tuple(range(18700, 18704))
ARMS = ("A", "AB")
PLAN = VariablePlan(style="late", passes=48, b_passes=8, epochs=16, rotate=True, b_mode="reset")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    output = args.folder / "variables-development.json.gz"
    if output.exists() or args.jobs < 1:
        parser.error("check output and jobs")
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run_graph, args.folder, args.binary, PLAN, seed, m, ARMS, False)
                   for seed, m in product(DEVELOPMENT, WORLDS)]
        runs = [f.result() for f in futures]
    dialog_roles.write(output, dict(version=VERSION, plan=asdict(PLAN), seeds=DEVELOPMENT,
                                    arms=ARMS, test=False, runs=runs))


if __name__ == "__main__":
    main()
