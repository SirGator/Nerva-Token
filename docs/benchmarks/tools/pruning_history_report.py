"""Compare the prefix-swapping effect within matched history windows."""

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
import sys

from associative_history_swaps import margins
from prose_history_comparison import load_windows


def compare(directory, label, *, run_name="pruning", arms=("full", "pruned")):
    runs = {}
    for arm in arms:
        actual, swapped = [load_windows(directory / f"{run_name}-{arm}-{label}-{mode}.tsv")
                           for mode in ("actual", "swapped")]
        margins(actual, swapped)
        runs[arm] = {key: (loss, swapped[key] - loss) for key, loss in actual.items()}
    control, candidate = (runs[arm] for arm in arms)
    if control.keys() != candidate.keys():
        raise ValueError(f"{label}: target windows differ across arms")

    groups = defaultdict(list)
    for (document, position, count, history), baseline in sorted(control.items()):
        other = candidate[document, position, count, history]
        groups[Path(document).name, history].append((count, baseline, other))
    for (document, history), windows in groups.items():
        targets = sum(count for count, _, _ in windows)
        control_loss = math.fsum(count * baseline[0] for count, baseline, _ in windows) / targets
        candidate_loss = math.fsum(count * other[0] for count, _, other in windows) / targets
        control_margin = math.fsum(count * baseline[1] for count, baseline, _ in windows) / targets
        candidate_margin = math.fsum(count * other[1] for count, _, other in windows) / targets
        yield (label, document, history, len(windows), targets, f"{control_margin:.9f}",
               f"{candidate_margin:.9f}", f"{candidate_margin - control_margin:+.9f}",
               sum(baseline[1] > 0 for _, baseline, _ in windows),
               sum(other[1] > 0 for _, _, other in windows),
               f"{control_loss:.9f}", f"{candidate_loss:.9f}", f"{candidate_loss - control_loss:+.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model_seeds", nargs="+")
    parser.add_argument("--readout-ablation", action="store_true")
    args = parser.parse_args()
    if any(not label.isalnum() for label in args.model_seeds) or len(set(args.model_seeds)) != len(args.model_seeds):
        parser.error("provide distinct alphanumeric model seeds")
    run_name, arms = ("readout", ("backbone", "memory")) if args.readout_ablation else ("pruning", ("full", "pruned"))
    control, candidate = arms
    rows = [row for label in args.model_seeds for row in compare(args.directory, label, run_name=run_name, arms=arms)]
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("model_seed", "document", "history", "windows", "predictions", f"{control}_margin",
                     f"{candidate}_margin", "margin_change", f"{control}_positive_windows",
                     f"{candidate}_positive_windows", f"{control}_actual_loss",
                     f"{candidate}_actual_loss", "actual_loss_change"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
