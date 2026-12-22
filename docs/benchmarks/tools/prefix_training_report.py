"""Audit matched cold and warm prefix training and compare document losses."""

import argparse
import csv
from pathlib import Path
import sys

from associative_width_report import load
from pruning_history_report import compare as compare_history


def without_ablation(command, arm):
    flags = [argument for argument in command if argument.startswith("--prefix-ablation=")]
    flag = f"--prefix-ablation={arm}"
    if flags != [flag]:
        raise ValueError(f"expected exactly one {flag}")
    return tuple(argument for argument in command if argument != flag)


def compare(cold, warm, labels):
    for label in labels:
        cold_command, cold_config, cold_scores = load(cold, label, preserve_key_block=True)
        warm_command, warm_config, warm_scores = load(warm, label, preserve_key_block=True)
        if (without_ablation(cold_command, "cold") != without_ablation(warm_command, "warm")
                or cold_config[:-1] != warm_config[:-1]):
            raise ValueError(f"{label}: training arms differ beyond prefix ablation")
        for (split, document), (count, correct, loss, retention) in sorted(cold_scores.items()):
            other_count, other_correct, other_loss, other_retention = warm_scores[split, document]
            if count != other_count:
                raise ValueError(f"{label}/{document}: mismatched targets")
            yield (label, split, document, count, correct, other_correct, retention, other_retention,
                   f"{loss:.9f}", f"{other_loss:.9f}", f"{other_loss - loss:+.9f}",
                   f"{cold_config[-1]:.6f}", f"{warm_config[-1]:.6f}")


def compare_readout_histories(cold, warm, labels):
    for label in labels:
        seed = f"seed{label.replace('-', '')}"
        cold_rows, warm_rows = (
            {row[1:5]: row for row in compare_history(directory, seed, run_name="readout",
                                                     arms=("backbone", "memory"))}
            for directory in (cold, warm)
        )
        for row in compare_history(cold, seed, run_name="readout",
                                   arms=("memory", "memory"), candidate_directory=warm):
            key = row[1:5]
            cold_baseline, warm_baseline = cold_rows[key], warm_rows[key]
            yield (*row, cold_baseline[5], warm_baseline[5], cold_baseline[10], warm_baseline[10],
                   f"{float(warm_baseline[7]) - float(cold_baseline[7]):+.9f}",
                   f"{float(warm_baseline[12]) - float(cold_baseline[12]):+.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cold", type=Path)
    parser.add_argument("warm", type=Path)
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--history", nargs=2, type=Path, metavar=("COLD_HISTORY", "WARM_HISTORY"),
                        help="report paired prefix-swap losses after auditing the training commands")
    args = parser.parse_args()
    rows = list(compare(args.cold, args.warm, args.labels))
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    if args.history:
        history_rows = list(compare_readout_histories(*args.history, args.labels))
        writer.writerow(("model", "document", "history", "windows", "predictions", "cold_margin",
                         "warm_margin", "margin_change", "cold_positive_windows", "warm_positive_windows",
                         "cold_actual_loss", "warm_actual_loss", "actual_loss_change",
                         "cold_no_memory_margin", "warm_no_memory_margin",
                         "cold_no_memory_loss", "warm_no_memory_loss",
                         "memory_margin_interaction", "memory_loss_interaction"))
        writer.writerows(history_rows)
        return
    writer.writerow(("model", "split", "document", "targets", "cold_correct", "warm_correct",
                     "cold_retention", "warm_retention", "cold_loss", "warm_loss", "loss_change",
                     "cold_train_seconds", "warm_train_seconds"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
