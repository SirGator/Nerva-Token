"""Fit matched depth schedules and select convergence on validation text only."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import math
from pathlib import Path
import subprocess

from associative_write_fit import SEEDS, TEST, TRAIN, VALIDATION

MODES = ("full", "alternating")
UPDATES = 64
TARGETS = 1024


def execute(command, output):
    output.with_suffix(".command.txt").write_text("\n".join(map(str, command)) + "\n")
    with output.open("w") as stream:
        subprocess.run(command, stdout=stream, check=True)


def score(binary, model, corpus, output, selection, documents):
    execute([binary, "--score-halting", model, "48", str(TARGETS), selection,
             *(corpus / name for name in documents)], output)
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    for row in rows:
        counts = [int(value) for value in row["depth_counts"].split(",")]
        if (len(counts) != 2 or min(counts) < 0 or sum(counts) != TARGETS
                or int(row["targets"]) != TARGETS
                or sum(depth * count for depth, count in enumerate(counts, 1)) != int(row["iterations"])
                or not math.isfinite(float(row["loss"]))):
            raise ValueError(f"{output}: invalid score or depth counts")
    return rows


def select(validation):
    common = set.intersection(*(
        {row["tolerance"] for row in rows if row["policy"] == "adaptive"} for rows in validation
    ))
    qualified = []
    for tolerance in common:
        total = 0
        for rows in validation:
            full = next(row for row in rows if row["policy"] == "full")
            candidate = next(row for row in rows
                             if row["policy"] == "adaptive" and row["tolerance"] == tolerance)
            if (float(candidate["loss"]) - float(full["loss"]) > 0.01
                    or min(map(int, candidate["depth_counts"].split(","))) < math.ceil(0.02 * TARGETS)):
                break
            total += int(candidate["iterations"])
        else:
            qualified.append((total, float(tolerance), tolerance))
    return min(qualified)[2] if qualified else "fixed"


def validate_fit(log, updates, mode, targets_per_update=96, max_steps=2):
    if mode not in MODES or updates <= 0 or targets_per_update <= 0:
        raise ValueError("invalid depth fit settings")
    early = (updates + 1) // 2 * targets_per_update if mode == "alternating" else 0
    expected = (f"updates={updates} targets={updates * targets_per_update} "
                f"minimum_depth_targets={early} max_steps={max_steps}")
    summaries = [line for line in log.splitlines() if line.startswith("updates=")]
    if summaries != [expected]:
        raise ValueError("invalid depth fit training summary")


def fit(binary, corpus, output, mode, seed, checkpoint, updates):
    model = output / f"{mode}-{seed}.nt"
    log = model.with_suffix(".log")
    execute([binary, "--fit-halting-depth", checkpoint,
             model, str(updates), mode, *(corpus / name for name in TRAIN)], log)
    validate_fit(log.read_text(), updates, mode)
    if model.stat().st_size == 0:
        raise ValueError(f"{model}: empty export")
    validation = []
    for sweep in ("sweep", "sweep-large"):
        rows = score(binary, model, corpus, output / f"{mode}-{seed}-{sweep}.tsv", sweep, (VALIDATION,))
        validation.extend(row for row in rows if sweep == "sweep" or row["policy"] == "adaptive")
    return model, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--checkpoint", action="append", metavar="SEED=PATH",
                        help="use explicit training archives, one per seed")
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--workers", type=int, help="parallel fits (default: one for explicit checkpoints)")
    parser.add_argument("--validation-only", action="store_true", help="leave held-out test books untouched")
    args = parser.parse_args()
    workers = args.workers if args.workers is not None else (1 if args.checkpoint else 3)
    if min(workers, args.updates) <= 0:
        parser.error("updates and workers must be positive")
    checkpoints = {}
    if args.checkpoint:
        for record in args.checkpoint:
            seed, separator, path = record.partition("=")
            if not separator or not seed.isdecimal() or not path or int(seed) in checkpoints:
                parser.error("provide one SEED=PATH per checkpoint")
            checkpoints[int(seed)] = Path(path).resolve()
    else:
        checkpoints = {seed: args.corpus / f"bpe128-matched-8192-{seed}" / "training.nt" for seed in SEEDS}
    for path in checkpoints.values():
        if not path.is_file():
            parser.error(f"training checkpoint does not exist: {path}")
    args.binary = args.binary.resolve()
    args.output.mkdir()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {(mode, seed): pool.submit(fit, args.binary, args.corpus, args.output, mode, seed, checkpoints[seed], args.updates)
                for mode, seed in product(MODES, checkpoints)}
        with (args.output / "summary.tsv").open("w") as stream:
            fields = ("mode", "seed", "split", "document", "policy", "tolerance",
                      "targets", "loss", "seconds", "iterations", "depth_counts")
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n",
                                    extrasaction="ignore", quoting=csv.QUOTE_NONE)
            writer.writeheader()
            for mode in MODES:
                fitted = [jobs[mode, seed].result() for seed in checkpoints]
                selection = select([rows for _, rows in fitted])
                print(f"{mode}: selected {selection}", flush=True)
                for seed, (model, validation) in zip(checkpoints, fitted, strict=True):
                    splits = [("validation", validation)]
                    if not args.validation_only:
                        heldout = score(args.binary, model, args.corpus, args.output / f"{mode}-{seed}-test.tsv",
                                        selection, TEST)
                        splits.append(("test", heldout))
                    for split, rows in splits:
                        for row in rows:
                            row.update(mode=mode, seed=seed, split=split, document=Path(row["document"]).name)
                            writer.writerow(row)


if __name__ == "__main__":
    main()
