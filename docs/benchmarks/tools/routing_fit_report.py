"""Summarize matched static and dynamic routing runs by seed and split."""

import argparse
import csv
import sys
from pathlib import Path
from statistics import mean

from associative_write_fit import TEST, VALIDATION

DOCUMENTS = {"validation": {VALIDATION}, "test": set(TEST)}


def load(path, arm_key, loss_key, expected_arms):
    groups = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if "budget" in row and row["budget"] != "archive":
                continue
            arm = row[arm_key]
            if arm not in expected_arms:
                raise ValueError(f"{path}: unexpected arm {arm}")
            key = row["model"], row["split"]
            documents = groups.setdefault(key, {}).setdefault(arm, {})
            document = row["document"]
            if document in documents:
                raise ValueError(f"{path}: duplicate {key}/{arm}/{document}")
            budget = tuple(int(row[field]) for field in ("updates", "train_targets", "targets", "steps"))
            documents[document] = budget, float(row[loss_key]), int(row["aggregated_edges"])
    if not groups:
        raise ValueError(f"{path}: no completed measurements")
    for model, split in groups:
        if split not in DOCUMENTS or any((model, required) not in groups for required in DOCUMENTS):
            raise ValueError(f"{path}: missing or unexpected split for {model}")
        arms = groups[model, split]
        if arms.keys() != expected_arms or any(docs.keys() != DOCUMENTS[split] for docs in arms.values()):
            raise ValueError(f"{path}: incomplete measurements for {model}/{split}")
    return groups


def summarize(static, dynamic):
    if static.keys() != dynamic.keys():
        raise ValueError("the runs contain different models or splits")
    for (model, split), static_arms in sorted(static.items()):
        arms = static_arms | dynamic[model, split]
        reference = {doc: result[0] for doc, result in arms["archive"].items()}
        for arm, documents in arms.items():
            if {doc: result[0] for doc, result in documents.items()} != reference:
                raise ValueError(f"{model}/{split}/{arm}: mismatched documents or budgets")
            yield (model, split, arm, len(documents), sum(budget[2] for budget in reference.values()),
                   f"{mean(result[1] for result in documents.values()):.6f}",
                   sum(result[2] for result in documents.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("static", type=Path)
    parser.add_argument("dynamic", type=Path)
    args = parser.parse_args()
    static = load(args.static, "topology", "loss_after", {"amplitude", "usage"})
    dynamic = load(args.dynamic, "training", "loss", {"archive", "budget4"})
    rows = list(summarize(static, dynamic))
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("model", "split", "arm", "documents", "targets", "mean_loss", "aggregated_edges"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
