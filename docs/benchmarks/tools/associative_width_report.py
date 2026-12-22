"""Audit matched key-block experiments and report quality per matrix size."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

from associative_write_fit import score_rows

CONFIG = re.compile(r"associative_rule=(\S+) key_block=(\d+) key_width=(\d+) value_width=(\d+)")
SECONDS = re.compile(r"^train_seconds=(\S+)$", re.MULTILINE)
MATRIX_BYTES = re.compile(r"^associative_matrix_bytes_per_session=(\d+)$", re.MULTILINE)
UPDATE = re.compile(r"^update=(\d+) train_loss=", re.MULTILINE)


def load(directory, label, *, preserve_key_block=False):
    stem = directory / label
    command = json.loads(stem.with_suffix(".command.json").read_text())
    log = stem.with_suffix(".log").read_text()
    config = CONFIG.search(log)
    seconds = SECONDS.search(log)
    budget = UPDATE.findall(log)
    if not config or not seconds or not budget or budget[-1] != command[4]:
        raise ValueError(f"{label}: missing model dimensions or incomplete training")
    rule, block, keys, values = config.groups()
    seconds = float(seconds[1])
    block, keys, values = map(int, (block, keys, values))
    if not math.isfinite(seconds) or seconds <= 0 or min(block, keys, values) <= 0:
        raise ValueError(f"{label}: invalid training time or matrix dimensions")
    matrix_bytes = 4 * keys * values
    recorded = MATRIX_BYTES.search(log)
    if recorded and int(recorded[1]) != matrix_bytes:
        raise ValueError(f"{label}: incorrect matrix size")
    contract = tuple(arg for index, arg in enumerate(command)
                     if index != 3 and (preserve_key_block or not arg.startswith("--key-block=")))
    return contract, (rule, block, keys, values, matrix_bytes, seconds), score_rows(stem.with_suffix(".tsv"))


def compare(baseline, candidate, labels):
    for label in labels:
        a, b = load(baseline, label), load(candidate, label)
        if a[0] != b[0] or a[1][0] != b[1][0] or a[1][3] != b[1][3] or a[1][1] == b[1][1]:
            raise ValueError(f"{label}: comparison must change only the key block")
        for (split, name), (count, _, loss, retention) in sorted(a[2].items()):
            other_count, _, other_loss, other_retention = b[2][split, name]
            if count != other_count:
                raise ValueError(f"{label}/{name}: mismatched targets")
            yield (label, split, name, count, a[1][1], b[1][1], a[1][4], b[1][4], a[1][5], b[1][5],
                   f"{retention:.9f}", f"{other_retention:.9f}",
                   f"{loss:.9f}", f"{other_loss:.9f}", f"{other_loss - loss:+.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("labels", nargs="+", metavar="SEED-RULE")
    args = parser.parse_args()
    rows = list(compare(args.baseline, args.candidate, args.labels))
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("model", "split", "document", "targets", "baseline_block", "candidate_block",
                     "baseline_matrix_bytes", "candidate_matrix_bytes", "baseline_train_seconds",
                     "candidate_train_seconds", "baseline_retention", "candidate_retention", "baseline_loss", "candidate_loss", "loss_change"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
