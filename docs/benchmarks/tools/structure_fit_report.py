"""Verify matching full-graph and pruning runs and summarize their trade-offs."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean
import sys

from associative_write_fit import TEST, VALIDATION

SPLITS = {VALIDATION: "validation", **dict.fromkeys(TEST, "test")}
MATCHED_FIELDS = ("updates", "train_targets", "split", "targets", "steps")


def load(path):
    runs = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["model"], int(row["prune_update"])
            documents = runs.setdefault(key, {})
            document = row["document"]
            if document not in SPLITS or row["split"] != SPLITS[document] or document in documents:
                raise ValueError(f"{path}: unexpected or repeated document {key}/{document}")
            for field in ("loss", "training_seconds"):
                if not math.isfinite(float(row[field])) or float(row[field]) <= 0:
                    raise ValueError(f"{path}: invalid {field} for {key}/{document}")
            documents[document] = row
    if not runs or any(documents.keys() != SPLITS.keys() for documents in runs.values()):
        raise ValueError(f"{path}: incomplete training or evaluation")
    return runs


def summarize(controls, candidates):
    if any(update != 0 for _, update in controls):
        raise ValueError("the control must contain only unchanged topologies")
    if {model for model, _ in controls} != {model for model, _ in candidates}:
        raise ValueError("the runs contain different models")
    for (model, update), documents in sorted(candidates.items()):
        baseline = controls[model, 0]
        if update <= 0 or update >= int(documents[VALIDATION]["updates"]):
            raise ValueError(f"{model}: invalid pruning update {update}")
        for doc, row in documents.items():
            reference = baseline[doc]
            if any(row[field] != reference[field] for field in MATCHED_FIELDS):
                raise ValueError(f"{model}/{doc}: mismatched training or evaluation budget")
            if int(row["aggregated_edges"]) >= int(reference["aggregated_edges"]):
                raise ValueError(f"{model}/{doc}: pruning did not reduce inference work")
        for split in ("validation", "test"):
            selected = [doc for doc in documents if SPLITS[doc] == split]
            loss = mean(float(documents[doc]["loss"]) for doc in selected)
            full = mean(float(baseline[doc]["loss"]) for doc in selected)
            yield (model, update, split, f"{full:.6f}", f"{loss:.6f}", f"{loss - full:+.6f}",
                   sum(int(baseline[doc]["aggregated_edges"]) for doc in selected),
                   sum(int(documents[doc]["aggregated_edges"]) for doc in selected),
                   baseline[VALIDATION]["training_edge_slots"], documents[VALIDATION]["training_edge_slots"],
                   baseline[VALIDATION]["training_seconds"], documents[VALIDATION]["training_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("pruning", type=Path)
    args = parser.parse_args()
    rows = list(summarize(load(args.control), load(args.pruning)))
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("model", "prune_update", "split", "control_loss", "pruned_loss", "loss_change",
                     "control_aggregated_edges", "pruned_aggregated_edges", "control_training_edge_slots",
                     "pruned_training_edge_slots", "control_training_seconds", "pruned_training_seconds"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
