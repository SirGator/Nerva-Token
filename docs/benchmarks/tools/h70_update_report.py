"""Audit H70-E counterfactual updates and summarize both prospective criteria."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

SEEDS = (801, 809, 811, 821, 823, 827, 829, 839, 853, 857)
FILLERS = (911, 919)
DELAYS = (0, 16, 64)
ARMS = ("Fixed", "Learned", "ActivityOnly", "Erased")
TRIALS = 960
COUNTS = ("trials", "before_all", "update_correct", "old_recalled", "unchanged_correct",
          "paired_update", "paired_preserved", "paired_all", "before_and_after")
HEADER = ("seed", "filler_seed", "delay", "arm", *COUNTS)


def audit_cell(key, row):
    n = row["trials"]
    if n != TRIALS or any(row[m] < 0 for m in COUNTS) or row["before_all"] > n:
        raise ValueError(f"{key}: invalid trial counts")
    if row["update_correct"] + row["old_recalled"] > 2 * n:
        raise ValueError(f"{key}: new and old values must be disjoint")
    for paired, hits, k in (("paired_update", "update_correct", 2),
                            ("paired_preserved", "unchanged_correct", 6)):
        # A failed trial contributes at most k - 1 individual successes.
        p = row[paired]
        if not k * p <= row[hits] <= k * p + (k - 1) * (n - p):
            raise ValueError(f"{key}: {paired} incompatible with {hits}")
    for both, left, right in (("paired_all", "paired_update", "paired_preserved"),
                              ("before_and_after", "paired_all", "before_all")):
        if not row[left] + row[right] - n <= row[both] <= min(row[left], row[right]):
            raise ValueError(f"{key}: impossible intersection {both}")
    if row["arm"] == "Erased" and row["paired_update"]:
        raise ValueError(f"{key}: correct paired update after erasure")


def read(paths):
    rows = {}
    for path in paths:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if tuple(reader.fieldnames or ()) != HEADER:
                raise ValueError(f"{path}: wrong header")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path}:{reader.line_num}: wrong column count")
                for field in ("seed", "filler_seed", "delay", *COUNTS):
                    row[field] = int(row[field])
                key = (row["seed"], row["filler_seed"], row["delay"], row["arm"])
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                audit_cell(key, row)
                rows[key] = row
    expected = set(product(SEEDS, FILLERS, DELAYS, ARMS))
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    for key, row in rows.items():
        seed, _, delay, arm = key
        if arm == "Erased" or delay == 0:
            reference = rows[seed, FILLERS[0], 0, arm]
            if any(row[m] != reference[m] for m in COUNTS):
                raise ValueError(f"{key}: inconsistent erased or zero-delay control")
    return rows


def decisions(rows, seed):
    def successes(delay, arm):
        return sum(rows[seed, f, delay, arm]["before_and_after"] for f in FILLERS)

    n = len(FILLERS) * TRIALS
    immediate = 2 * successes(0, "Learned") >= n
    delayed = all(10 * (successes(16, "Learned") - successes(16, control)) >= n
                  for control in ("Fixed", "ActivityOnly"))
    return dict(immediate=immediate, delayed_gain=delayed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    rows = read(args.paths)
    if args.combine:
        writer = csv.DictWriter(sys.stdout, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
        return
    print("delay", "arm", *COUNTS, sep="\t")
    for delay, arm in product(DELAYS, ARMS):
        cells = [rows[s, f, delay, arm] for s, f in product(SEEDS, FILLERS)]
        print(delay, arm, *(sum(r[m] for r in cells) for m in COUNTS), sep="\t")
    results = {s: decisions(rows, s) for s in SEEDS}
    for name in results[SEEDS[0]]:
        passing = [s for s in SEEDS if results[s][name]]
        print(name, f"{len(passing)}/{len(SEEDS)}", "pass" if len(passing) >= 8 else "fail",
              *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
