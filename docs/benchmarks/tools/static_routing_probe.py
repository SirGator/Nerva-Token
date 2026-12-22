"""Compare dynamic routing with fixed structural subgraphs at matched edge counts."""

import argparse
import csv
from pathlib import Path
import subprocess

from associative_write_fit import TEST, TRAIN, VALIDATION
from routing_budget_audit import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("models", nargs="+", metavar="LABEL=TRAINING_CHECKPOINT")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    args.output.mkdir()
    with (args.output / "summary.tsv").open("w") as stream:
        fields = ("model", "topology", "synapses", "document", "budget", "targets", "loss",
                  "seconds", "steps", "aggregated_edges")
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        seen = set()
        for identity in args.models:
            name, separator, path = identity.partition("=")
            if not separator or not name.isalnum() or not path or name in seen:
                parser.error(f"invalid model identity {identity!r}")
            seen.add(name)
            checkpoint = Path(path)
            output = args.output / name
            command = [args.binary, "--derive-static-routing", checkpoint, output, "4",
                       *(args.corpus / book for book in TRAIN)]
            text = subprocess.check_output(command, text=True)
            sizes = {key: int(count) for key, count in (line.split("=") for line in text.splitlines())}
            if not 0 < sizes["amplitude_edges"] == sizes["usage_edges"] < sizes["original_edges"]:
                raise ValueError(f"{name}: static graph sizes differ")
            documents = (VALIDATION, *TEST)
            baseline = score(args.binary, checkpoint.with_name("model.nt"), args.corpus,
                             ("archive", "4"), documents, output / "original.tsv")
            writer.writerows(row | {"model": name, "topology": "original", "synapses": sizes["original_edges"]}
                             for row in baseline)
            dynamic = {row["document"]: row for row in baseline if row["budget"] == "4"}
            for topology in ("amplitude", "usage"):
                rows = score(args.binary, output / f"{topology}.nt", args.corpus,
                             ("archive",), documents, output / f"{topology}.tsv")
                for row in rows:
                    if any(row[key] != dynamic[row["document"]][key]
                           for key in ("targets", "steps", "aggregated_edges")):
                        raise ValueError(f"{name}/{topology}: static and dynamic budgets differ")
                    writer.writerow(row | {"model": name, "topology": topology,
                                           "synapses": sizes[f"{topology}_edges"]})
            stream.flush()


if __name__ == "__main__":
    main()
