"""Estimate local early-exit costs on a shared full-depth recurrent trace."""

import argparse
import csv
from collections import defaultdict
from itertools import groupby
import math
from pathlib import Path
import subprocess

from associative_write_fit import SEEDS, TEST, VALIDATION
from halting_depth_fit import MODES, TARGETS


def measure(binary, model, corpus, output, documents, followup):
    command = [binary, "--probe-halting-depth", model, "48", str(TARGETS), f"--followup={followup}",
               *(corpus / doc for doc in documents)]
    with output.open("w") as stream:
        subprocess.run(command, stdout=stream, check=True)
    records = defaultdict(list)
    with output.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            doc = Path(row["document"]).name
            margin, shallow, full = (float(row[name]) for name in ("shallow_margin", "shallow_loss", "full_loss"))
            if not all(math.isfinite(value) and value >= 0 for value in (margin, shallow, full)):
                raise ValueError(f"{output}: invalid loss or confidence")
            if int(row["position"]) != len(records[doc]):
                raise ValueError(f"{output}: nonconsecutive target position")
            count = int(row["followup_tokens"])
            later = float(row["followup_loss_delta"])
            if not 0 <= count <= followup or not math.isfinite(later):
                raise ValueError(f"{output}: invalid follow-up")
            records[doc].append((margin, shallow - full, count, later))
    if set(records) != set(documents) or any(len(rows) != TARGETS for rows in records.values()):
        raise ValueError(f"{output}: incomplete probe")
    return records


def choose_threshold(validation):
    values = sorted(((margin, seed, cost) for seed, rows in validation.items() for margin, cost in rows),
                    reverse=True)
    totals = dict.fromkeys(validation, 0.0)
    best = math.inf
    for margin, group in groupby(values, key=lambda row: row[0]):
        for _, seed, cost in group:
            totals[seed] += cost
        if all(total <= 0.01 * len(validation[seed]) for seed, total in totals.items()):
            best = margin
    return best


def compare(rows, threshold):
    chosen = [cost for margin, cost in rows if margin >= threshold]
    oracle = sorted(cost for _, cost in rows)[:len(chosen)]
    return len(chosen), math.fsum(chosen) / len(rows), math.fsum(oracle) / len(rows)


def carryover(rows, horizon):
    complete = [(local, later) for _, local, count, later in rows if count == horizon]
    favorable = [(local, later) for local, later in complete if local <= 0.0]
    reversed_count = sum(local + later > 0.0 for local, later in favorable)
    mean_later = math.fsum(later for _, later in favorable) / max(1, len(favorable) * horizon)
    return len(complete), len(favorable), reversed_count, mean_later


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "fits", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--followup", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.followup < 48:
        parser.error("--followup must be in [0, 47]")
    args.output.mkdir()
    with (args.output / "summary.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        extra_columns = ("complete_followups", "locally_favorable", "reversed_after_followup",
                         "mean_later_loss_delta_for_locally_favorable") if args.followup else ()
        writer.writerow(("training", "seed", "split", "document", "threshold", "targets", "early",
                         "local_loss_delta", "oracle_local_loss_delta",
                         "shallow_no_worse", "oracle_10pct_local_loss_delta", *extra_columns))
        for mode in MODES:
            validation = {}
            for seed in SEEDS:
                model = args.fits / f"{mode}-{seed}.nt"
                path = args.output / f"{mode}-{seed}-validation.tsv"
                validation[seed] = measure(args.binary.resolve(), model, args.corpus, path, (VALIDATION,), args.followup)[VALIDATION]
            threshold = choose_threshold({seed: [row[:2] for row in rows] for seed, rows in validation.items()})
            for seed in SEEDS:
                model = args.fits / f"{mode}-{seed}.nt"
                path = args.output / f"{mode}-{seed}-test.tsv"
                test = measure(args.binary.resolve(), model, args.corpus, path, TEST, args.followup)
                for split, documents in (("validation", {VALIDATION: validation[seed]}), ("test", test)):
                    for doc, rows in documents.items():
                        early, delta, oracle = compare([row[:2] for row in rows], threshold)
                        extra = carryover(rows, args.followup) if args.followup else ()
                        costs = sorted(row[1] for row in rows)
                        oracle_tenth = math.fsum(costs[:len(rows) // 10]) / len(rows)
                        writer.writerow((mode, seed, split, doc, threshold, len(rows), early,
                                         f"{delta:.9f}", f"{oracle:.9f}",
                                         sum(cost <= 0 for cost in costs), f"{oracle_tenth:.9f}", *extra))


if __name__ == "__main__":
    main()
