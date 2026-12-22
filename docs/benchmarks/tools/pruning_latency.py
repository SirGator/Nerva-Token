"""Repeat serial, alternating CPU inference measurements for full and pruned archives."""

import argparse
import csv
from pathlib import Path
from statistics import median

from associative_write_fit import TEST
from routing_budget_audit import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("models", nargs="+", metavar="LABEL=FULL,PRUNED")
    parser.add_argument("--rounds", default=5, type=int)
    parser.add_argument("--document", action="append", help="evaluate a file in the corpus directory")
    args = parser.parse_args()
    documents = args.document or TEST
    if len(set(documents)) != len(documents) or any(Path(name).name != name for name in documents):
        parser.error("provide distinct document basenames within the corpus directory")
    models = {}
    for value in args.models:
        label, separator, paths = value.partition("=")
        full, comma, pruned = paths.partition(",")
        if not separator or not comma or not label.isalnum() or label in models or not full or not pruned:
            parser.error(f"invalid model pair {value!r}")
        models[label] = {"full": Path(full), "pruned": Path(pruned)}
    if args.rounds < 2:
        parser.error("at least two rounds are required")
    args.output.mkdir()

    with (args.output / "summary.tsv").open("w") as stream:
        fields = ("model", "round", "arm", "document", "targets", "steps", "aggregated_edges", "loss", "seconds")
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for label, archives in models.items():
            reference = {}
            totals = {arm: [] for arm in archives}
            for repeat in range(1, args.rounds + 1):
                order = archives if repeat % 2 else reversed(archives)
                for arm in order:
                    rows = score(args.binary.resolve(), archives[arm], args.corpus, ("archive",), documents,
                                 args.output / f"{label}-{repeat}-{arm}.tsv")
                    for row in rows:
                        row.pop("budget")
                        key = arm, row["document"]
                        signature = tuple(row[field] for field in ("targets", "steps", "loss", "aggregated_edges"))
                        if reference.setdefault(key, signature) != signature:
                            raise ValueError(f"{label}/{key}: repeated inference changed results")
                        writer.writerow(row | {"model": label, "round": repeat, "arm": arm})
                    totals[arm].append(sum(float(row["seconds"]) for row in rows))
                stream.flush()
            for document in documents:
                full = reference["full", document]
                pruned = reference["pruned", document]
                if full[:2] != pruned[:2] or int(pruned[3]) >= int(full[3]):
                    raise ValueError(f"{label}/{document}: invalid pruning comparison")
            ratios = [pruned / full for full, pruned in zip(totals["full"], totals["pruned"], strict=True)]
            print(f"{label} median_paired_ratio={median(ratios):.6f} "
                  f"min_ratio={min(ratios):.6f} max_ratio={max(ratios):.6f}")


if __name__ == "__main__":
    main()
