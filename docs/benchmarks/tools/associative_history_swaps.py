"""Measure associative memory with aligned long histories and a fixed recent tail."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import math
from pathlib import Path
import subprocess

from associative_write_fit import RULES, SEEDS, TEST
from prose_history_comparison import load_windows

HISTORIES = (64, 256, 1024)
TAIL = 16
STRIDE = 256
TARGETS = 16


def margins(actual, swapped, *, tail=TAIL):
    if actual.keys() != swapped.keys():
        raise ValueError("actual and swapped target windows differ")
    grouped = defaultdict(list)
    for (document, position, count, history), true_loss in sorted(actual.items()):
        if count > TARGETS or position < max(HISTORIES) + 1 or (position - 1) % STRIDE:
            raise ValueError("unexpected target window")
        grouped[document, history].append((position, count, swapped[document, position, count, history] - true_loss))
    documents = {key[0] for key in grouped}
    if {Path(document).name for document in documents} != set(TEST):
        raise ValueError("unexpected test documents")
    if set(grouped) != set(product(documents, HISTORIES)):
        raise ValueError("missing or unexpected history")
    rows = []
    for (document, history), windows in sorted(grouped.items()):
        if [window[:2] for window in windows] != [window[:2] for window in grouped[document, HISTORIES[0]]]:
            raise ValueError("target windows differ across histories")
        predictions = sum(count for _, count, _ in windows)
        mean_margin = math.fsum(count * difference for _, count, difference in windows) / predictions
        rows.append((Path(document).name, history, tail, len(windows), predictions, mean_margin))
    return rows


def evaluate(binary, corpus, output, archive, order, rule, seed, *, readout=("--archived-readout",), tail=TAIL):
    command = [str(binary.resolve()), "--score-window-boundaries", str(archive), *readout,
               str(STRIDE), str(TARGETS), "--histories=" + ",".join(map(str, HISTORIES)), "--per-boundary"]
    scores = {}
    for control in ("actual", "swapped"):
        path = output / f"{order}-{rule}-{seed}-{control}.tsv"
        swap = [f"--swap-prefix-before-tail={tail}"] if control == "swapped" else []
        with path.open("w") as stream:
            subprocess.run([*command, *swap, *[str(corpus / book) for book in TEST]],
                           stdout=stream, check=True)
        scores[control] = load_windows(path)
    return scores["actual"].keys(), margins(scores["actual"], scores["swapped"], tail=tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "after", "before", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--order", choices=("after", "before"))
    parser.add_argument("--rule", choices=RULES)
    args = parser.parse_args()
    args.output.mkdir()
    fits = {"after": args.after, "before": args.before}
    orders = (args.order,) if args.order else fits
    rules = (args.rule,) if args.rule else RULES
    tasks = list(product(orders, rules, SEEDS))
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [
            pool.submit(evaluate, args.binary, args.corpus, args.output, fits[order] / f"{seed}-{rule}.nt",
                        order, rule, seed)
            for order, rule, seed in tasks
        ]
        reference = None
        with (args.output / "summary.tsv").open("w") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(("order", "rule", "seed", "document", "history", "shared_tail",
                             "windows", "predictions", "margin"))
            for task, job in zip(tasks, jobs, strict=True):
                keys, rows = job.result()
                if reference is not None and keys != reference:
                    raise ValueError(f"{task}: target windows differ across models")
                reference = keys
                writer.writerows((*task, *row[:-1], f"{row[-1]:.9f}") for row in rows)
                stream.flush()


if __name__ == "__main__":
    main()
