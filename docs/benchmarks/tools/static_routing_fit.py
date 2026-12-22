"""Fine-tune fixed sparse graphs and verify that their inference work is unchanged."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from associative_write_fit import TEST, VALIDATION
from routing_budget_audit import score
from routing_budget_fit import TARGETS_PER_UPDATE, fit

TOPOLOGIES = ("amplitude", "usage")


def measure(binary, corpus, source, output, label, topology, updates):
    checkpoint = source / label / f"{topology}-training.nt"
    original = score(binary, source / label / f"{topology}.nt", corpus, ("archive",),
                     (VALIDATION, *TEST), output / f"{label}-{topology}-before.tsv")
    trained = fit(binary, corpus, checkpoint, output, f"{label}-{topology}", "archive", updates, None,
                  evaluation_budgets=("archive",))
    after = {row["document"]: row for row in trained if row["budget"] == "archive"}
    paired = []
    for row in original:
        result = after[row["document"]]
        if any(result[key] != row[key] for key in ("targets", "steps", "aggregated_edges")):
            raise ValueError(f"{label}/{topology}: fine-tuning changed graph work")
        paired.append((row, result))
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    if args.updates <= 0 or len(set(args.models)) != len(args.models) or any(
        not label.isalnum() for label in args.models
    ):
        parser.error("provide positive updates and distinct alphanumeric model labels")
    args.output.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool, (args.output / "summary.tsv").open("w") as stream:
        fields = ("model", "topology", "updates", "train_targets", "split", "document",
                  "targets", "steps", "aggregated_edges", "loss_before", "loss_after", "seconds_after")
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        jobs = {(label, topology): pool.submit(
            measure, args.binary.resolve(), args.corpus, args.source, args.output, label, topology, args.updates,
        ) for label, topology in product(args.models, TOPOLOGIES)}
        for (label, topology), job in jobs.items():
            for before, after in job.result():
                split = "validation" if after["document"] == VALIDATION else "test"
                writer.writerow((label, topology, args.updates, args.updates * TARGETS_PER_UPDATE, split, after["document"],
                                 after["targets"], after["steps"], after["aggregated_edges"],
                                 before["loss"], after["loss"], after["seconds"]))
            stream.flush()


if __name__ == "__main__":
    main()
