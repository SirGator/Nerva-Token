"""Compare prefix ablations on exactly aligned, held-out target windows."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def load_windows(path):
    windows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = (
                row["document"], int(row["first_target_token_index"]),
                int(row["predicted_tokens"]), int(row["history_tokens"]),
            )
            loss = float(row["nats_per_token"])
            if key in windows or key[1] < 1 or key[2] < 1 or key[3] < 0 or not math.isfinite(loss):
                raise ValueError(f"{path}: invalid or duplicate window {key}")
            windows[key] = loss
    if not windows:
        raise ValueError(f"{path}: no scored windows")
    return windows


def compare(arms, baseline_history, extended_history):
    labels = iter(arms)
    reference = arms[next(labels)].keys()
    for arm in labels:
        if arms[arm].keys() != reference:
            raise ValueError(f"{arm}: document, target positions, counts or histories differ")

    targets = defaultdict(set)
    for document, start, count, history in reference:
        targets[document, start, count].add(history)
    histories = set.union(*targets.values())
    if not {baseline_history, extended_history} <= histories:
        raise ValueError("requested histories are missing")
    if any(available != histories for available in targets.values()):
        raise ValueError("some targets are missing a history")

    documents = defaultdict(list)
    for window in sorted(targets):
        documents[window[0]].append(window)
    result = {}
    for arm, scores in arms.items():
        reports = {}
        for document, windows in documents.items():
            n_predictions = sum(window[-1] for window in windows)
            means = {
                history: math.fsum(
                    scores[(*window, history)] * window[-1] for window in windows
                ) / n_predictions
                for history in sorted(histories)
            }
            changes = [
                scores[(*window, extended_history)] - scores[(*window, baseline_history)]
                for window in windows
            ]
            reports[document] = {
                "windows": len(windows),
                "predictions": n_predictions,
                "loss_by_history": means,
                "delta": math.fsum(
                    change * window[-1] for change, window in zip(changes, windows, strict=True)
                ) / n_predictions,
                "improved": sum(change < 0 for change in changes),
                "unchanged": sum(change == 0 for change in changes),
                "worsened": sum(change > 0 for change in changes),
            }
        result[arm] = reports
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-history", type=int, default=16)
    parser.add_argument("--extended-history", type=int, default=2048)
    parser.add_argument("arms", nargs="+", metavar="NAME=TSV")
    args = parser.parse_args()
    arms = {}
    for argument in args.arms:
        name, separator, path = argument.partition("=")
        if not separator or not name or not path or name in arms:
            parser.error(f"expected a distinct NAME=TSV, got {argument!r}")
        arms[name] = load_windows(Path(path))
    print(json.dumps(compare(arms, args.baseline_history, args.extended_history), indent=2))


if __name__ == "__main__":
    main()
