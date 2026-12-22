"""Measure actual synapse aggregations and select routing budgets on validation."""

import argparse
import csv
from itertools import product
import math
from pathlib import Path

from associative_write_fit import TEST, VALIDATION
from token_halting_policy import run

BUDGETS = ("archive", "1", "2", "4", "8", "16", "32")
TARGETS = 256


def select(validation):
    best = None
    for budget in BUDGETS[1:]:
        work = 0
        for rows in validation.values():
            loss, edges = rows[budget]
            baseline, baseline_edges = rows["archive"]
            if loss - baseline > 0.01 or edges >= baseline_edges:
                break
            work += edges
        else:
            candidate = (work, int(budget), budget)
            best = candidate if best is None else min(best, candidate)
    return "archive" if best is None else best[2]


def score(binary, model, corpus, budgets, documents, output):
    rows = run([binary, "--score-routing-budget", model, "256", str(TARGETS), ",".join(budgets),
                *(corpus / book for book in documents)], output)
    expected = set(product(documents, budgets))
    for row in rows:
        book = Path(row["document"]).name
        key = (book, row["budget"])
        loss, seconds = float(row["loss"]), float(row["seconds"])
        if (key not in expected or int(row["targets"]) != TARGETS or int(row["steps"]) <= 0
                or int(row["aggregated_edges"]) < 0 or not math.isfinite(loss) or loss < 0
                or not math.isfinite(seconds) or seconds <= 0.0):
            raise ValueError(f"{output}: invalid result {key}")
        expected.remove(key)
        row["document"] = book
    if expected:
        raise ValueError(f"{output}: missing results {expected}")
    for book in documents:
        if len({row["steps"] for row in rows if row["document"] == book}) != 1:
            raise ValueError(f"{output}: routing changed the step budget for {book}")
    return rows


def compare_builds(baseline, candidate, corpus, output, models):
    budgets = ("archive", "1", "4")
    with (output / "paired.tsv").open("w") as stream:
        fields = ("model", "round", "build", "document", "budget", "targets", "loss",
                  "seconds", "steps", "aggregated_edges")
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        builds = {"baseline": baseline, "candidate": candidate}
        for label, model in models.items():
            for repeat in range(1, 6):
                order = builds if repeat % 2 else reversed(builds)
                rows = {build: score(builds[build], model, corpus, budgets, (VALIDATION,),
                                     output / f"{label}-{repeat}-{build}.tsv") for build in order}
                for before, after in zip(rows["baseline"], rows["candidate"], strict=True):
                    if any(before[field] != after[field] for field in (
                            "document", "budget", "targets", "loss", "steps", "aggregated_edges")):
                        raise ValueError(f"{label} round {repeat}: optimized routing changes measured behavior")
                for build, values in rows.items():
                    writer.writerows(row | {"model": label, "round": repeat, "build": build} for row in values)
                stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("models", nargs="+", metavar="LABEL=MODEL")
    parser.add_argument("--paired-baseline", type=Path)
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    models = {}
    for value in args.models:
        label, separator, path = value.partition("=")
        if not separator or not label or not path or label in models or not label.isalnum():
            parser.error(f"invalid model identity {value!r}")
        models[label] = Path(path)
    args.output.mkdir()
    if args.paired_baseline:
        compare_builds(args.paired_baseline.resolve(), args.binary, args.corpus, args.output, models)
        return
    with (args.output / "summary.tsv").open("w") as stream:
        fields = ("model", "split", "document", "budget", "targets", "loss",
                  "seconds", "steps", "aggregated_edges")
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        validation = {}
        for label, model in models.items():
            rows = score(args.binary, model, args.corpus, BUDGETS, (VALIDATION,),
                         args.output / f"{label}-validation.tsv")
            validation[label] = {row["budget"]: (float(row["loss"]), int(row["aggregated_edges"]))
                                 for row in rows}
            writer.writerows(row | {"model": label, "split": "validation"} for row in rows)
            stream.flush()
        selected = select(validation)
        print(f"selected={selected}", flush=True)
        for label, model in models.items():
            budgets = tuple(dict.fromkeys(("archive", selected)))
            rows = score(args.binary, model, args.corpus, budgets, TEST, args.output / f"{label}-test.tsv")
            writer.writerows(row | {"model": label, "split": "test"} for row in rows)


if __name__ == "__main__":
    main()
