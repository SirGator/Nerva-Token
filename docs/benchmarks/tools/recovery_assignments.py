"""Run, resume or audit the independently blocked variable assignment series."""
from argparse import ArgumentParser
from pathlib import Path

from recovery.assignment_study import BRANCHES, FIRST, PRACTICE, Block, read_pair


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--binary", type=Path, help="train missing stages, otherwise audit only")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--starts", type=int, choices=FIRST, nargs="+")
    group.add_argument("--practice", action="store_true", help="separate short engineering check")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--deep", action="store_true", help="regenerate and verify all curricula")
    parser.add_argument("--describe", action="store_true", help="show the plan without reading trials")
    args = parser.parse_args()
    starts = (PRACTICE,) if args.practice else args.starts or FIRST
    if args.jobs < 1 or len(set(starts)) != len(starts):
        parser.error("check number of jobs and unique blocks")
    for start in starts:
        block = Block(start)
        print(block.seeds, block.plan, len(BRANCHES), "plus B", block.longer.b_passes, flush=True)
        if args.describe:
            continue
        read_pair(args.folder, block, binary=args.binary, deep=args.deep, jobs=args.jobs)
        print("verified", start, flush=True)


if __name__ == "__main__":
    main()
