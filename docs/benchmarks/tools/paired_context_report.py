"""Summarize same-window context swaps for NERVA and the reference Transformer."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

HEADER = ("document", "history", "shared_tail", "position", "targets", "condition",
          "nerva_loss", "transformer_loss")


REPORT_HEADER = ("document", "history", "shared_tail", "model", "windows", "predictions",
                 "actual_loss", "swapped_loss", "margin")
WINDOW_HEADER = ("positive_windows", "negative_windows", "unchanged_windows", "largest_absolute_window_margin")


def report(log, *, window_details=False):
    lines = log.splitlines()
    start = lines.index("\t".join(HEADER))
    windows = {}
    groups = defaultdict(list)
    for row in csv.DictReader(lines[start:], delimiter="\t", quoting=csv.QUOTE_NONE):
        document = Path(json.loads(row["document"])).name
        history, tail, position, targets = (int(row[key]) for key in HEADER[1:5])
        key = document, history, tail, position, targets
        condition = row["condition"]
        losses = tuple(float(row[key]) for key in HEADER[-2:])
        if (condition not in ("actual", "swapped") or not 1 <= targets <= 16
                or not 1 <= tail <= history or position <= history
                or not all(math.isfinite(value) and value >= 0.0 for value in losses)):
            raise ValueError(f"{key}: invalid context swap row")
        statuses = windows.setdefault(key, {})
        if condition in statuses:
            raise ValueError(f"{key}: duplicate context swap condition")
        statuses[condition] = losses
    if not windows:
        raise ValueError("the paired context run did not score any windows")
    for (document, history, tail, position, targets), pair in sorted(windows.items()):
        if pair.keys() != {"actual", "swapped"}:
            raise ValueError(f"{document}/{history}/{position}: missing paired condition")
        groups[document, history, tail].append((position, targets, pair))
    reference = {}
    histories = defaultdict(set)
    for (document, history, tail), rows in groups.items():
        positions = [(position, targets) for position, targets, _ in rows]
        histories[document, tail].add(history)
        if reference.setdefault((document, tail), positions) != positions:
            raise ValueError(f"{document}: target windows differ across context lengths")
        count = sum(targets for _, targets, _ in rows)
        for index, model in enumerate(("nerva", "transformer")):
            actual = math.fsum(targets * pair["actual"][index] for _, targets, pair in rows) / count
            swapped = math.fsum(targets * pair["swapped"][index] for _, targets, pair in rows) / count
            result = (document, history, tail, model, len(rows), count,
                      f"{actual:.9f}", f"{swapped:.9f}", f"{swapped - actual:+.9f}")
            if window_details:
                margins = [pair["swapped"][index] - pair["actual"][index] for _, _, pair in rows]
                result += (sum(delta > 0 for delta in margins), sum(delta < 0 for delta in margins),
                           sum(delta == 0 for delta in margins), f"{max(map(abs, margins)):.9f}")
            yield result
    if len({frozenset(values) for values in histories.values()}) != 1 or any(len(values) != 2 for values in histories.values()):
        raise ValueError("expected the same two history lengths for every document")


def write_report(stream, rows, *, window_details=False):
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(REPORT_HEADER + (WINDOW_HEADER if window_details else ()))
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--window-details", action="store_true",
                        help="include the sign counts and largest absolute paired difference")
    args = parser.parse_args()
    rows = list(report(args.log.read_text(), window_details=args.window_details))
    write_report(sys.stdout, rows, window_details=args.window_details)


if __name__ == "__main__":
    main()
