"""Audit the next-token Fast pilot and summarize its loss and verb scores."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median

HEADER = (
    "neurons seed mode phase update train_targets scored_targets nll bigram_nll "
    "verb_hits bigram_verb_hits verb_cases seconds peak_rss_kib"
).split()
KEYS = [
    (width, seed, mode)
    for width in (1000, 10000)
    for seed in range(13401, 13404)
    for mode in ("fast", "no-write")
] + [(1000000, 13401, "fast")]
LONG_KEYS = [
    (1000, seed, mode)
    for seed in range(13411, 13414)
    for mode in ("fast", "no-write")
]


def audit(path, long=False):
    groups = {key: {} for key in (LONG_KEYS if long else KEYS)}
    baseline = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            model = (int(row["neurons"]), int(row["seed"]), row["mode"])
            phase, update = row["phase"], int(row["update"])
            key = phase, update
            if model not in groups or key in groups[model]:
                raise ValueError(f"unknown or duplicate row {model} {key}")
            large = model[0] == 1000000
            exposure = 22 if large else 88
            if int(row["train_targets"]) != update * exposure:
                raise ValueError(f"incorrect cumulative targets {model} {key}")
            if float(row["seconds"]) < 0 or not math.isfinite(float(row["seconds"])):
                raise ValueError(f"invalid elapsed time {model} {key}")
            if int(row["peak_rss_kib"]) <= 0:
                raise ValueError(f"invalid process memory {model} {key}")
            if phase == "build":
                if update != 0 or row["scored_targets"] != "0":
                    raise ValueError(f"invalid build phase {model} {key}")
            else:
                for quantity in ("nll", "bigram_nll"):
                    value = float(row[quantity])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f"invalid {quantity} {model} {key}")
                if phase == "train":
                    if int(row["scored_targets"]) != exposure:
                        raise ValueError(f"incorrect batch size {model} {key}")
                else:
                    cases = 2 if large else 24
                    if int(row["verb_cases"]) != cases or int(row["scored_targets"]) != 22 * cases:
                        raise ValueError(f"incorrect evaluation budget {model} {key}")
                    for field in ("verb_hits", "bigram_verb_hits"):
                        if not 0 <= int(row[field]) <= cases:
                            raise ValueError(f"invalid verb count {model} {key}")
                # Widths and arms at the same budget process identical data.
                anchor = (large, "test" if phase == "test-no-write" else phase, update)
                value = row["bigram_nll"], row["bigram_verb_hits"]
                if baseline.setdefault(anchor, value) != value:
                    raise ValueError(f"mismatched bigram reference {model} {key}")
            groups[model][key] = row
    for model, rows in groups.items():
        large = model[0] == 1000000
        updates = 4 if large else 1024 if long else 128
        wanted = {("build", 0), ("test", 0), ("test", updates)}
        wanted.update(("train", i) for i in range(1, updates + 1))
        if not large:
            wanted.update(("validation", i) for i in range(0, updates + 1, updates // 4))
            if model[2] == "fast":
                wanted.add(("test-no-write", updates))
        if rows.keys() != wanted:
            raise ValueError(f"incomplete schedule {model}: {wanted ^ rows.keys()}")
    return groups


def report(groups, long=False):
    print("neurons\tseed\tmode\ttargets\tinitial_nll\tfinal_nll\tbigram_nll"
          "\tverb_hits\tverb_cases\tablated_nll\tablated_verb_hits\tmedian_update_s\tpeak_gib")
    for (width, seed, mode), rows in groups.items():
        updates = 4 if width == 1000000 else 1024 if long else 128
        initial, final = rows["test", 0], rows["test", updates]
        ablated = rows.get(("test-no-write", updates), {})
        time = median(float(row["seconds"]) for (phase, _), row in rows.items() if phase == "train")
        peak = max(int(row["peak_rss_kib"]) for row in rows.values()) / 1024**2
        print(width, seed, mode, final["train_targets"], initial["nll"], final["nll"],
              final["bigram_nll"], final["verb_hits"], final["verb_cases"],
              ablated.get("nll", "NA"), ablated.get("verb_hits", "NA"),
              f"{time:.4f}", f"{peak:.3f}", sep="\t")
    print("neurons\tmode\tvalidation_update\tmean_nll\tverb_hits\tverb_cases")
    widths = (1000,) if long else (1000, 10000)
    seeds = range(13411, 13414) if long else range(13401, 13404)
    updates = 1024 if long else 128
    for width in widths:
        for mode in ("fast", "no-write"):
            for update in range(0, updates + 1, updates // 4):
                cells = [groups[width, seed, mode]["validation", update] for seed in seeds]
                print(width, mode, update, f"{mean(float(row['nll']) for row in cells):.6f}",
                      sum(int(row["verb_hits"]) for row in cells),
                      sum(int(row["verb_cases"]) for row in cells), sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--long", action="store_true", help="audit the longer 1000-neuron pilot")
    args = parser.parse_args()
    report(audit(args.data, args.long), args.long)
