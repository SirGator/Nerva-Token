"""Verify and summarize the matched H97 swapped-assignment runs."""
import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import mean, median

HEADER = ("neurons seed mode weight phase update train_targets prefix_replay_tokens "
          "scored_targets nll_or_objective verb_nll verbs restricted paired preferred "
          "assigned switched seconds").split()
METRICS = HEADER[10:17]
MODELS = {
    (1000, seed, mode, weight): 1024
    for seed in range(13501, 13504)
    for mode in ("fast", "no-write")
    for weight in (0, 16, 64)
}
MODELS.update({(10000, 13501, "fast", weight): 256 for weight in (0, 64)})


def schedule(model):
    updates = MODELS[model]
    yield "validation", 0
    yield "test", 0
    for update in range(1, updates + 1):
        yield "train", update
        if update % (updates // 4) == 0:
            yield "validation", update
    yield "test", updates
    if model[2] == "fast":
        yield "test-no-write", updates


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        if rows.fieldnames != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"{path}: malformed row")
            yield row


def model_id(row):
    return int(row["neurons"]), int(row["seed"]), row["mode"], int(row["weight"])


def validate(model, rows):
    if [(r["phase"], int(r["update"])) for r in rows] != list(schedule(model)):
        raise ValueError(f"{model}: wrong evaluation or update schedule")
    for row in rows:
        phase, update = row["phase"], int(row["update"])
        if (
            int(row["train_targets"]) != update * 88
            or int(row["prefix_replay_tokens"]) != update * (76 if model[3] else 0)
            or int(row["scored_targets"]) != (88 if phase == "train" else 1408)
        ):
            raise ValueError(f"{model} {phase} {update}: wrong token counts")
        for key in ("nll_or_objective", "seconds"):
            value = float(row[key])
            if not (isfinite(value) and value >= 0):
                raise ValueError(f"{model} {phase} {update}: invalid {key}")
        if phase == "train":
            if any(row[key] != "NA" for key in METRICS):
                raise ValueError(f"{model} {update}: reported verb metrics during training")
            continue
        loss = float(row["verb_nll"])
        verbs, restricted, paired, preferred, assigned, switched = (
            int(row[key]) for key in METRICS[1:]
        )
        if not (
            0 <= loss < float("inf") and 0 <= verbs <= restricted <= 64
            and 0 <= paired <= min(verbs // 2, switched)
            and 0 <= preferred <= assigned <= 32 and 0 <= switched <= 32
        ):
            raise ValueError(f"{model} {phase} {update}: invalid evaluation metrics")


def audit(rows):
    runs = {model: [] for model in MODELS}
    for row in rows:
        runs[model_id(row)].append(row)
    for model, records in runs.items():
        validate(model, records)
    return runs


def archive(raw, path):
    runs = {}
    for model in MODELS:
        source = raw / ("-".join(map(str, model)) + ".tsv")
        rows = list(read(source))
        if any(model_id(row) != model for row in rows):
            raise ValueError(f"{source}: wrong model metadata")
        validate(model, rows)
        runs[model] = rows
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for rows in runs.values():
            writer.writerows(rows)
    return runs


def report(runs):
    print("neurons\tseed\tmode\tweight\teval\t" + "\t".join(HEADER[9:17]))
    for model, rows in runs.items():
        final = rows[-2:] if model[2] == "fast" else rows[-1:]
        for row in final:
            print(*model, row["phase"], *(row[key] for key in HEADER[9:17]), sep="\t")

    print("neurons\tmode\tweight\teval\tnll\tverb_nll\tverbs\tverb_targets\t"
          "paired\tpair_targets\tpreferred\tassigned\tswitched\tmedian_train_s")
    for width, mode, weight in dict.fromkeys((w, m, l) for w, _, m, l in MODELS):
        group = [rows for (w, _, m, l), rows in runs.items() if (w, m, l) == (width, mode, weight)]
        runtime = median(float(r["seconds"]) for rows in group for r in rows if r["phase"] == "train")
        for phase in ("test", "test-no-write") if mode == "fast" else ("test",):
            cells = [next(r for r in reversed(rows) if r["phase"] == phase) for rows in group]
            avg = [f"{mean(float(c[key]) for c in cells):.6f}" for key in HEADER[9:11]]
            counts = {key: sum(int(c[key]) for c in cells) for key in METRICS[1:]}
            print(width, mode, weight, phase, *avg, counts["verbs"], 64 * len(cells),
                  counts["paired"], 32 * len(cells), counts["preferred"], counts["assigned"],
                  counts["switched"], f"{runtime:.6f}", sep="\t")

    successes = []
    for seed in range(13501, 13504):
        base = runs[1000, seed, "fast", 0][-2]
        paired = runs[1000, seed, "fast", 64][-2]
        successes.append(int(paired["paired"]) - int(base["paired"]))
    print(f"Primary differences: {successes}. Meets +7 per seed: {min(successes) >= 7}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--archive", type=Path, help="directory with the individual run TSVs")
    args = parser.parse_args()
    report(archive(args.archive, args.data) if args.archive else audit(read(args.data)))
