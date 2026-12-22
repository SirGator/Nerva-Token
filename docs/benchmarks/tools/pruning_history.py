"""Measure shared-tail history swaps across topologies or readout ablations."""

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
    parser.add_argument("--readout-ablation", action="store_true",
                        help="pass LABEL=DECLARATIVE_ARCHIVE and compare its stored readout against its backbone")
    args = parser.parse_args()
    if not 1 <= args.shared_tail <= min(HISTORIES):
        parser.error("shared tail must fit inside the shortest history")
    pairs = {}
    readouts = {"backbone": ("--archived-backbone",), "memory": ("--archived-readout",)} if args.readout_ablation else {
        "full": (), "pruned": (),
    }
    run_name = "readout" if args.readout_ablation else "pruning"
    for value in args.models:
        label, equals, paths = value.partition("=")
        if not label.isalnum() or label in pairs or not equals:
            parser.error(f"invalid model identity {value!r}")
        entries = [paths, paths] if args.readout_ablation else paths.split(",")
        if len(entries) != len(readouts) or any(not entry for entry in entries):
            parser.error(f"invalid archive paths for {value!r}")
        pairs[label] = dict(zip(readouts, map(Path, entries), strict=True))
    args.output.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool, (args.output / "summary.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("model_seed", "arm", "document", "history", "shared_tail", "windows",
                         "predictions", "margin"))
        reference = None
        for label, archives in pairs.items():
            jobs = {arm: pool.submit(evaluate, args.binary, args.corpus, args.output, archive,
                                     run_name, arm, label, readout=readouts[arm], tail=args.shared_tail)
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
