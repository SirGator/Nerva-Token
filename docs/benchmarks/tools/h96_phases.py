"""Check phase schedules, match structure counts and summarize H96 runs."""
import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import mean, median

HEADER = ("neurons seed arm stage update phase targets live_neurons live_edges scored nll "
          "verbs pairs added_neurons added_edges removed_neurons removed_edges rate_factor "
          "seconds peak_rss_kib").split()
MODELS = {
    (1000, seed, arm): (1024, 128, 4, 64)
    for seed in range(13501, 13504) for arm in ("fixed", "scheduled", "local", "plastic")
}
MODELS.update({
    (10000, 13501, arm): (256, 32, 4, 24) for arm in ("scheduled", "plastic")
})
MODELS[999999, 13501, "plastic"] = (3, 1, 1, 1)


def schedule(arm, total, interval):
    boundary = max(1, total // interval // 4) * interval
    name = lambda update: ("fixed" if arm == "fixed" else
                           "development" if update <= boundary else
                           "consolidation" if update <= 2 * boundary else "fine-tuning")
    yield "build", 0, name(0)
    yield "test", 0, name(0)
    if total > 3:
        yield "validation", 0, name(0)
    for update in range(1, total + 1):
        yield "train", update, name(update)
        if update % interval == 0:
            yield "validation", update, name(update)
    yield "test", total, name(total)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != HEADER:
            raise ValueError(f"{path}: wrong header")
        rows = list(reader)
        if any(set(row) != set(HEADER) or None in row.values() for row in rows):
            raise ValueError(f"{path}: malformed row")
        return rows


def model_id(row):
    return int(row["neurons"]), int(row["seed"]), row["arm"]


def archive(raw, path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for model in MODELS:
            source = raw / ("-".join(map(str, model)) + ".tsv")
            rows = read(source)
            if any(model_id(row) != model for row in rows):
                raise ValueError(f"{source}: wrong model metadata")
            writer.writerows(rows)


def audit(path):
    runs = {model: [] for model in MODELS}
    for row in read(path):
        runs[model_id(row)].append(row)
    for model, rows in runs.items():
        width, _, arm = model
        updates, interval, batch, cases = MODELS[model]
        if [(r["stage"], int(r["update"]), r["phase"]) for r in rows] != list(schedule(arm, updates, interval)):
            raise ValueError(f"unexpected schedule at {model}")
        neurons, edges = width, width * 16
        for row in rows:
            step, stage, phase = int(row["update"]), row["stage"], row["phase"]
            if int(row["targets"]) != 22 * batch * step or int(row["peak_rss_kib"]) <= 0:
                raise ValueError(f"invalid data or resource count at {model} {step}")
            if not (isfinite(float(row["seconds"])) and float(row["seconds"]) >= 0.):
                raise ValueError(f"invalid timing at {model} {step}")
            born, formed, dead, removed = (int(row[key]) for key in
                ("added_neurons", "added_edges", "removed_neurons", "removed_edges"))
            if not (0 <= born <= 1 and formed == 2 * born and dead >= 0 and removed >= 0):
                raise ValueError(f"invalid topology change at {model} {step}")
            if (born or formed) and (arm, stage, phase) != ("plastic", "train", "development"):
                raise ValueError(f"growth outside development at {model} {step}")
            if (dead or removed) and ((arm, stage, phase) != ("plastic", "train", "consolidation") or removed > 2):
                raise ValueError(f"invalid pruning at {model} {step}")
            neurons += born - dead
            edges += formed - removed
            if (neurons, edges) != (int(row["live_neurons"]), int(row["live_edges"])):
                raise ValueError(f"inconsistent live topology at {model} {step}")
            if stage != "build" and not isfinite(float(row["nll"])):
                raise ValueError(f"nonfinite loss at {model} {step}")
            if stage == "train":
                factor = {"fixed": 1., "development": 1., "consolidation": .5, "fine-tuning": .2}[phase]
                if int(row["scored"]) != batch * 22 or float(row["rate_factor"]) != factor:
                    raise ValueError(f"invalid training targets or rate at {model} {step}")
            elif stage in ("validation", "test"):
                hits, pairs = int(row["verbs"]), int(row["pairs"])
                if int(row["scored"]) != cases * 22 or not (0 <= hits <= cases and 0 <= pairs <= hits // 2):
                    raise ValueError(f"invalid evaluation counts at {model} {step}")
    return runs


def report(runs):
    print("neurons\tseed\tarm\tinitial_nll\tfinal_nll\tverbs\tpairs\tadded_neurons"
          "\tadded_edges\tremoved_neurons\tremoved_edges\tfinal_neurons\tfinal_edges\tmedian_train_s\tpeak_gib")
    for model, rows in runs.items():
        final = rows[-1]
        changes = [sum(int(r[field]) for r in rows) for field in
                   ("added_neurons", "added_edges", "removed_neurons", "removed_edges")]
        time = median(float(r["seconds"]) for r in rows if r["stage"] == "train")
        peak = max(int(r["peak_rss_kib"]) for r in rows) / 1024**2
        print(*model, rows[1]["nll"], final["nll"], final["verbs"], final["pairs"], *changes,
              final["live_neurons"], final["live_edges"], f"{time:.6f}", f"{peak:.5f}", sep="\t")
    print("arm\tmean_test_nll\tverb_hits\tpairs")
    for arm in ("fixed", "scheduled", "local", "plastic"):
        cells = [runs[1000, seed, arm][-1] for seed in range(13501, 13504)]
        print(arm, f"{mean(float(c['nll']) for c in cells):.9f}", sum(int(c["verbs"]) for c in cells),
              sum(int(c["pairs"]) for c in cells), sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--archive", type=Path, help="directory with the individual phase run TSVs")
    args = parser.parse_args()
    if args.archive:
        archive(args.archive, args.data)
    report(audit(args.data))
