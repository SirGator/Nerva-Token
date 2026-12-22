"""Compare post-hoc routing limits with matched budget-aware continuation training."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess

from associative_write_fit import TEST, TRAIN, VALIDATION
from routing_budget_audit import score

LIMIT = "4"
ARMS = ("archive", "budget4")
TARGETS_PER_UPDATE = 96


def fit(binary, corpus, checkpoint, output, label, arm, updates, schedule, *,
        evaluation_budgets=("archive", LIMIT)):
    stem = output / f"{label}-{arm}"
    model = stem.with_suffix(".nt")
    budgets = {"archive": None, "budget4": LIMIT, "curriculum": schedule}
    flag = [f"--incoming-budget={budgets[arm]}"] if budgets[arm] else []
    command = [binary, "--fit-halting-depth", checkpoint, model, str(updates), "full",
               *flag, *(corpus / book for book in TRAIN)]
    stem.with_suffix(".command.txt").write_text("\n".join(map(str, command)) + "\n")
    log = stem.with_suffix(".log")
    with log.open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    records = log.read_text().splitlines()
    expected = f"updates={updates} targets={updates * TARGETS_PER_UPDATE} minimum_depth_targets=0 max_steps=2"
    if expected not in records or (arm != "archive" and f"incoming_budget={LIMIT}" not in records):
        raise ValueError(f"{label}/{arm}: incorrect training budget")
    if arm == "curriculum":
        stages = schedule.split(",")
        for index, budget in enumerate(stages):
            start = (index * updates + len(stages) - 1) // len(stages)
            if f"routing_stage_start={start} incoming_budget={budget}" not in records:
                raise ValueError(f"{label}: missing curriculum stage {budget}")
    return score(binary, model, corpus, evaluation_budgets, (VALIDATION, *TEST),
                 stem.with_suffix(".tsv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("models", nargs="+", metavar="LABEL=CHECKPOINT")
    parser.add_argument("--curriculum", help="run a decreasing budget curriculum ending at 4")
    args = parser.parse_args()
    models = {}
    for value in args.models:
        label, separator, path = value.partition("=")
        if not separator or not label.isalnum() or label in models or not path:
            parser.error(f"invalid model identity {value!r}")
        models[label] = Path(path)
    if args.updates <= 0:
        parser.error("--updates must be positive")
    if args.curriculum:
        try:
            budgets = list(map(int, args.curriculum.split(",")))
        except ValueError:
            parser.error("--curriculum requires comma-separated integer budgets")
        if (len(budgets) < 2 or budgets[-1] != int(LIMIT)
                or any(a <= b for a, b in zip(budgets, budgets[1:]))
                or len(budgets) > args.updates):
            parser.error("--curriculum must decrease to 4, with one or more updates per stage")
    arms = ("curriculum",) if args.curriculum else ARMS
    args.output.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool, (args.output / "summary.tsv").open("w") as stream:
        fields = ("model", "training", "updates", "train_targets", "split", "document", "budget",
                  "targets", "loss", "seconds", "steps", "aggregated_edges")
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        jobs = {(label, arm): pool.submit(fit, args.binary.resolve(), args.corpus, models[label],
                                         args.output, label, arm, args.updates, args.curriculum)
                for label, arm in product(models, arms)}
        for (label, arm), job in jobs.items():
            rows = job.result()
            if arm != "archive":
                archived = {r["document"]: r for r in rows if r["budget"] == "archive"}
                for row in rows:
                    if any(row[key] != archived[row["document"]][key]
                           for key in ("loss", "aggregated_edges", "steps", "targets")):
                        raise ValueError(f"{label}: archived routing differs from trained budget")
            for row in rows:
                split = "validation" if row["document"] == VALIDATION else "test"
                writer.writerow(row | {"model": label, "training": arm, "updates": args.updates,
                                       "train_targets": args.updates * TARGETS_PER_UPDATE, "split": split})
            stream.flush()


if __name__ == "__main__":
    main()
