"""Select bounded first-step activity thresholds on validation traces."""

import argparse
import csv
from itertools import product
import math
from pathlib import Path

from associative_write_fit import SEEDS, TEST, VALIDATION
from halting_depth_fit import MODES, TARGETS
from token_halting_policy import run


def candidates(activity):
    values = sorted(activity)
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("invalid calibration activity")
    indices = [max(0, math.ceil(len(values) * fraction) - 1) for fraction in (0.01, 0.02, 0.05, 0.10, 0.20)]
    return dict.fromkeys((direction, values[index if direction == "low" else -index - 1])
                         for direction, index in product(("low", "high"), indices))


def select(rows, baseline):
    eligible = [(rule, early, loss) for rule, early, loss in rows if early and loss - baseline <= 0.01]
    if not eligible:
        return ("full", 0.0)
    return min(eligible, key=lambda row: (-row[1], row[2], row[0]))[0]


def score(binary, model, rule, corpus, books, output):
    direction, threshold = rule
    rows = run([binary, "--score-activity-halting", model, "48", str(TARGETS), direction, str(threshold),
                *(corpus / book for book in books)], output)
    scores = {}
    for row in rows:
        book = Path(row["document"]).name
        early, steps, targets = (int(row[key]) for key in ("early", "iterations", "targets"))
        loss = float(row["loss"])
        if (book in scores or targets != TARGETS or not 0 <= early <= targets
                or steps != 2 * targets - early or not math.isfinite(loss) or loss < 0):
            raise ValueError(f"{output}: invalid scored trace")
        scores[book] = (early, loss)
    if set(scores) != set(books):
        raise ValueError(f"{output}: missing or unexpected documents")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "fits", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    args.output.mkdir()
    full = ("full", 0.0)
    with (args.output / "summary.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("training", "seed", "split", "document", "direction", "threshold",
                         "targets", "early", "steps", "full_loss", "policy_loss", "loss_delta"))
        for mode, seed in product(MODES, SEEDS):
            label = f"{mode}-{seed}"
            model = args.fits / f"{label}.nt"
            probe = run([args.binary, "--probe-halting-depth", model, "48", str(TARGETS),
                         args.corpus / VALIDATION], args.output / f"{label}-activity.tsv")
            if len(probe) != TARGETS:
                raise ValueError(f"{label}: incomplete activity trace")
            baseline = score(args.binary, model, full, args.corpus, (VALIDATION,),
                             args.output / f"{label}-validation-full.tsv")[VALIDATION]
            validation = [(full, *baseline)]
            for index, rule in enumerate(candidates([float(row["activity"]) for row in probe])):
                result = score(args.binary, model, rule, args.corpus, (VALIDATION,),
                               args.output / f"{label}-candidate-{index}.tsv")[VALIDATION]
                validation.append((rule, *result))
                writer.writerow((mode, seed, "validation", VALIDATION, *rule, TARGETS, result[0],
                                 2 * TARGETS - result[0], baseline[1], result[1], result[1] - baseline[1]))
            chosen = select(validation, baseline[1])
            (control, adapted) = [
                score(args.binary, model, rule, args.corpus, TEST, args.output / f"{label}-test-{arm}.tsv")
                for arm, rule in (("full", full), ("selected", chosen))
            ]
            for book in TEST:
                early, loss = adapted[book]
                writer.writerow((mode, seed, "test", book, *chosen, TARGETS, early,
                                 2 * TARGETS - early, control[book][1], loss, loss - control[book][1]))
            stream.flush()


if __name__ == "__main__":
    main()
