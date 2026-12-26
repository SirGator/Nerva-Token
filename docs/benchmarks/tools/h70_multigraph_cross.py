"""Cross the H70-H graph groups with both filler pairs without retuning."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

from h70_multigraph_report import ARMS, COHORTS, read
from h70_read_report import read_design
from h70_update_report import HEADER, TRIALS

PRIMARY = Path(__file__).resolve().parents[1] / "h70-multigraph.tsv"
SEEDS = tuple(s for seeds, _ in COHORTS.values() for s in seeds)
FILLERS = tuple(f for _, fillers in COHORTS.values() for f in fillers)


def load(paths):
    primary = read([PRIMARY])
    # Joint audit also checks zero-delay and erased counts across all four fillers.
    all_rows = read_design([PRIMARY, *paths], {"all": (SEEDS, FILLERS)}, ARMS)
    return all_rows, sorted(all_rows.keys() - primary.keys())


def totals(rows):
    for arm in ("OpenRead", "Multi"):
        for group, (seeds, _) in COHORTS.items():
            for pair, (_, fillers) in COHORTS.items():
                hits = sum(rows[s, f, 64, arm]["before_and_after"] for s, f in product(seeds, fillers))
                yield arm, group, pair, hits, len(seeds) * len(fillers) * TRIALS
        for f in FILLERS:
            hits = sum(rows[s, f, 64, arm]["before_and_after"] for s in SEEDS)
            yield arm, "all", f, hits, len(SEEDS) * TRIALS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    rows, extra = load(args.paths)
    if args.combine:
        writer = csv.DictWriter(sys.stdout, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in extra)
        return
    print("arm", "graphs", "fillers", "hits", "trials", "percent", sep="\t")
    for arm, graphs, fillers, hits, trials in totals(rows):
        print(arm, graphs, fillers, hits, trials, f"{100 * hits / trials:.3f}", sep="\t")


if __name__ == "__main__":
    main()
