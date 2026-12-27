"""Archive and check the matched H95 runs, then report test and readout scores."""
import argparse
import csv
from collections import defaultdict
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

SEEDS = (13501, 13502, 13503)
ARMS = {
    1000: tuple(product(("fast", "no-write"), (1, 8, 32))),
    10000: (("fast", 1), ("fast", 32), ("no-write", 32)),
}
MODELS = [(width, seed, mode, weight)
          for width, arms in ARMS.items()
          for seed in SEEDS for mode, weight in arms]
KEY = "neurons seed mode weight".split()
TRAIN = KEY + ("phase update train_targets scored_targets nll bigram_nll "
               "verb_hits bigram_verb_hits verb_cases seconds peak_rss_kib").split()
PAIR = KEY + "phase update cases restricted paired preference switched".split()
FROZEN = "seed mode features case target predicted".split()
TRAINED = KEY + "features case target predicted".split()


def read(path, header):
    with path.open(encoding="utf-8", newline="") as src:
        reader = csv.DictReader(src, delimiter="\t")
        if reader.fieldnames != header:
            raise ValueError(f"{path}: wrong header")
        rows = list(reader)
        if any(set(row) != set(header) or None in row.values() for row in rows):
            raise ValueError(f"{path}: malformed row")
        return rows


def write(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream, delimiter="\t", lineterminator="\n")
        out.writerow(fields)
        out.writerows(rows)


def model_id(row):
    return int(row["neurons"]), int(row["seed"]), row["mode"], int(row["weight"])


def trained_rows(directory, seed, weight, rows, header):
    stem = f"{seed}-{weight}"
    repeat = read(directory / f"{stem}.tsv", header)
    if any([row[k] for k in header[:-2]] != [other[k] for k in header[:-2]]
           for row, other in zip(rows, repeat, strict=True)):
        raise ValueError(f"{directory / stem}: readout rerun differs")
    return [line.split("\t")[1:]
            for line in (directory / f"{stem}.log").read_text(encoding="utf-8").splitlines()
            if line.startswith("H95-readout\t")]


def assemble(raw, endpoint, normalized, archive):
    training, pairs, probes, normalized_probes = [], [], [], []
    raw_header = [field for field in TRAIN if field != "weight"]
    for width, seed, mode, weight in MODELS:
        stem = f"{width}-{seed}-{mode}-{weight}"
        rows = read(raw / f"{stem}.tsv", raw_header)
        for row in rows:
            row["weight"] = weight
            if model_id(row) != (width, seed, mode, weight):
                raise ValueError(f"{stem}: wrong run metadata")
            training.append([row[k] for k in TRAIN])
        for line in (raw / f"{stem}.log").read_text(encoding="utf-8").splitlines():
            if line.startswith("H95\t"):
                pairs.append(line.split("\t")[1:])
        if width == 1000 and mode == "fast" and weight in (1, 32):
            probes.extend(trained_rows(endpoint, seed, weight, rows, raw_header))
            if weight == 1:
                normalized_probes.extend(trained_rows(normalized, seed, weight, rows, raw_header))
    write(archive / "h95-weighted.tsv", TRAIN, training)
    write(archive / "h95-pairs.tsv", PAIR, pairs)
    write(archive / "h95-trained-readout.tsv", TRAINED, probes)
    write(archive / "h95-trained-normalized-readout.tsv", TRAINED, normalized_probes)


def schedule(width, mode):
    end = 1024 if width == 1000 else 256
    checks = {("validation", i) for i in range(0, end + 1, end // 4)}
    checks.update((("test", 0), ("test", end)))
    if mode == "fast":
        checks.add(("test-no-write", end))
    return end, checks


def audit(archive):
    train = {key: {} for key in MODELS}
    probes = {key: {} for key in MODELS}
    bigram = {}
    for row in read(archive / "h95-weighted.tsv", TRAIN):
        model = model_id(row)
        phase, step = row["phase"], int(row["update"])
        cases = train[model]
        if (phase, step) in cases or int(row["train_targets"]) != step * 88:
            raise ValueError(f"duplicate or invalid budget at {model} {phase} {step}")
        if phase != "build":
            expected = 88 if phase == "train" else 64 * 22
            if int(row["scored_targets"]) != expected or not isfinite(float(row["nll"])):
                raise ValueError(f"invalid loss or targets at {model} {phase} {step}")
            ref = (row["bigram_nll"], row["bigram_verb_hits"])
            anchor = ("test" if phase == "test-no-write" else phase, step)
            if bigram.setdefault(anchor, ref) != ref:
                raise ValueError(f"different data reference at {model} {phase} {step}")
        cases[phase, step] = row
    for row in read(archive / "h95-pairs.tsv", PAIR):
        model = model_id(row)
        key = row["phase"], int(row["update"])
        if key in probes[model] or int(row["cases"]) != 64:
            raise ValueError(f"duplicate or invalid count at {model} {key}")
        counts = {metric: int(row[metric]) for metric in PAIR[-4:]}
        correct = int(train[model][key]["verb_hits"])
        if not (0 <= correct <= counts["restricted"] <= 64
                and 0 <= counts["paired"] <= correct // 2
                and 0 <= counts["preference"] <= 32
                and counts["paired"] <= counts["switched"] <= 32):
            raise ValueError(f"inconsistent counterfactual metrics at {model} {key}")
        probes[model][key] = counts
    for model in MODELS:
        end, checks = schedule(model[0], model[2])
        updates = {("train", i) for i in range(1, end + 1)}
        if train[model].keys() != checks | updates | {("build", 0)}:
            raise ValueError(f"incomplete training schedule at {model}")
        if probes[model].keys() != checks:
            raise ValueError(f"incomplete pair schedule at {model}")
    return train, probes


def readout(archive, trained=False, normalized=False):
    filename = "h95-{}{}readout.tsv".format("trained-" if trained else "",
                                          "normalized-" if normalized else "")
    path = archive / filename
    groups = defaultdict(dict)
    targets = {}
    for row in read(path, TRAINED if trained else FROZEN):
        seed, case = int(row["seed"]), int(row["case"])
        features = int(row["features"])
        arm = row["weight"] if trained else row["mode"]
        if trained and (row["neurons"] != "1000" or row["mode"] != "fast"):
            raise ValueError("unexpected trained readout arm")
        key = seed, arm, features
        if case in groups[key] or targets.setdefault(case, row["target"]) != row["target"]:
            raise ValueError(f"duplicate case or inconsistent target at {key} {case}")
        groups[key][case] = row["target"] == row["predicted"]
    arms = (("1",) if normalized else ("1", "32")) if trained else ("fast", "no-write")
    if len(set(targets.values())) != 8 or groups.keys() != set(product(SEEDS, arms, (250, 1000))):
        raise ValueError(f"{path}: incomplete readout cases")
    for key, cases in groups.items():
        if cases.keys() != set(range(64)) or any(targets[i] == targets[i ^ 1] for i in cases):
            raise ValueError(f"{path}: invalid paired design {key}")
    return groups


def report(archive):
    train, pairs = audit(archive)
    print("neurons\tmode\tweight\tphase\tmean_nll\tverbs\tout_of\trestricted\tpaired\tpreference\tswitched")
    for width, expected in ARMS.items():
        for mode, weight in expected:
            models = [(width, seed, mode, weight) for seed in SEEDS]
            for phase in ("test", "test-no-write") if mode == "fast" else ("test",):
                schedules = [(m, (phase, schedule(width, mode)[0])) for m in models]
                loss = mean(float(train[m][key]["nll"]) for m, key in schedules)
                correct = sum(int(train[m][key]["verb_hits"]) for m, key in schedules)
                scores = [sum(pairs[m][key][metric] for m, key in schedules) for metric in PAIR[-4:]]
                print(width, mode, weight, phase, f"{loss:.9f}", correct, 192, *scores, sep="\t")
    gains = [int(train[1000, s, "fast", 32]["test", 1024]["verb_hits"])
             - int(train[1000, s, "fast", 1]["test", 1024]["verb_hits"]) for s in SEEDS]
    print("primary_deltas", *gains, "pass" if all(g >= 7 for g in gains) else "fail", sep="\t")
    print("state\tarm\tfeatures\tverbs\tout_of\tpairs\tout_of")
    spectra = {
        "frozen": readout(archive),
        "normalized": readout(archive, normalized=True),
        "trained": readout(archive, trained=True),
        "trained-normalized": readout(archive, trained=True, normalized=True),
    }
    for (seed, arm, width), rows in spectra["frozen"].items():
        if width == 1000 and rows != spectra["normalized"][seed, arm, width]:
            raise ValueError("the normalization control must preserve the full-width readout")
    for seed in SEEDS:
        if spectra["trained"][seed, "1", 1000] != spectra["trained-normalized"][seed, "1", 1000]:
            raise ValueError("the trained full-width readout must also be preserved")
    for state, groups in spectra.items():
        for arm in sorted({k[1] for k in groups}):
            for width in (250, 1000):
                rows = [groups[s, arm, width] for s in SEEDS]
                count = sum(sum(cases.values()) for cases in rows)
                paired = sum(sum(cases[i] and cases[i + 1] for i in range(0, 64, 2)) for cases in rows)
                print(state, arm, width, count, 192, paired, 96, sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--assemble", type=Path, help="directory with weighted run outputs")
    parser.add_argument("--endpoint", type=Path, help="directory with trained readout reruns")
    parser.add_argument("--normalized", type=Path, help="directory with trained normalized reruns")
    args = parser.parse_args()
    if args.assemble:
        if not args.endpoint or not args.normalized:
            parser.error("--assemble requires --endpoint and --normalized")
        assemble(args.assemble, args.endpoint, args.normalized, args.archive)
    report(args.archive)
