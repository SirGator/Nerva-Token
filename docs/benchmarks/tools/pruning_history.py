"""Measure shared-tail history swaps on paired full and pruned Token archives."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from associative_history_swaps import HISTORIES, TAIL, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("models", nargs="+", metavar="LABEL=FULL,PRUNED")
    parser.add_argument("--shared-tail", type=int, default=TAIL)
    args = parser.parse_args()
    if not 1 <= args.shared_tail <= min(HISTORIES):
        parser.error("shared tail must fit inside the shortest history")
    pairs = {}
    for value in args.models:
        label, equals, paths = value.partition("=")
        full, comma, pruned = paths.partition(",")
        if not label.isalnum() or label in pairs or not equals or not comma or not full or not pruned:
            parser.error(f"invalid model pair {value!r}")
        pairs[label] = {"full": Path(full), "pruned": Path(pruned)}
    args.output.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool, (args.output / "summary.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("model_seed", "arm", "document", "history", "shared_tail", "windows",
                         "predictions", "margin"))
        reference = None
        for label, archives in pairs.items():
            jobs = {arm: pool.submit(evaluate, args.binary, args.corpus, args.output, archive,
                                     "pruning", arm, label, readout=(), tail=args.shared_tail)
                    for arm, archive in archives.items()}
            for arm, job in jobs.items():
                keys, rows = job.result()
                if reference is not None and keys != reference:
                    raise ValueError(f"{label}/{arm}: target windows differ across archives")
                reference = keys
                writer.writerows((label, arm, *row[:-1], f"{row[-1]:.9f}") for row in rows)
            stream.flush()


if __name__ == "__main__":
    main()
