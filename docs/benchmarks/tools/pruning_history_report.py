"""Compare the prefix-swapping effect within matched history windows."""

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
import sys

from associative_history_swaps import margins
from prose_history_comparison import load_windows


def compare(directory, label, *, run_name="pruning", arms=("full", "pruned"), candidate_directory=None):
    runs = []
    for arm, source in zip(arms, (directory, candidate_directory or directory)):
        actual, swapped = [load_windows(source / f"{run_name}-{arm}-{label}-{mode}.tsv")
                           for mode in ("actual", "swapped")]
        margins(actual, swapped)
        runs.append({key: (loss, swapped[key] - loss) for key, loss in actual.items()})
    control, candidate = runs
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


def topology_interaction(directory, full_label, pruned_label):
    row_groups = {}
    window_keys = None
    for label in (full_label, pruned_label):
        windows = load_windows(directory / f"readout-backbone-{label}-actual.tsv")
        if window_keys is not None and windows.keys() != window_keys:
            raise ValueError("the topologies score different target windows")
        window_keys = windows.keys()
        row_groups[label] = {row[1:5]: row for row in compare(
            directory, label, run_name="readout", arms=("backbone", "memory"),
        )}
    for key, full in row_groups[full_label].items():
        pruned = row_groups[pruned_label][key]
        full_margin, pruned_margin = float(full[7]), float(pruned[7])
        full_loss, pruned_loss = float(full[12]), float(pruned[12])
        yield (*key, f"{full_margin:+.9f}", f"{pruned_margin:+.9f}",
               f"{pruned_margin - full_margin:+.9f}", f"{full_loss:+.9f}",
               f"{pruned_loss:+.9f}", f"{pruned_loss - full_loss:+.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model_seeds", nargs="+")
    parser.add_argument("--readout-ablation", action="store_true")
    parser.add_argument("--topology-interaction", action="store_true",
                        help="compare two readout ablations, listed in full then pruned order")
    args = parser.parse_args()
    if any(not label.isalnum() for label in args.model_seeds) or len(set(args.model_seeds)) != len(args.model_seeds):
        parser.error("provide distinct alphanumeric model seeds")
    if args.topology_interaction:
        if len(args.model_seeds) != 2 or not args.readout_ablation:
            parser.error("--topology-interaction needs --readout-ablation and two labels")
        rows = list(topology_interaction(args.directory, *args.model_seeds))
        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        writer.writerow(("document", "history", "windows", "predictions", "full_memory_margin_gain",
                         "pruned_memory_margin_gain", "margin_interaction", "full_memory_loss_change",
                         "pruned_memory_loss_change", "loss_interaction"))
        writer.writerows(rows)
        return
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
