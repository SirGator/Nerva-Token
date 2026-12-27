"""Verify the H98 joint training schedule, head installation and comparisons."""
import argparse
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

HEADER = ("seed arm phase update fit_targets joint_targets scored_targets nll verb_nll "
          "nonverb_nll verbs restricted paired preferred assigned switched seconds").split()
METRICS = HEADER[8:16]
SEEDS = range(13501, 13504)
ARMS = ("random", "raw", "all", "all-slow")
UPDATES = {arm: 1024 if arm == "random" else 960 for arm in ARMS}
PROBES = (1, 4, 16, 64, 256, 512, 960)


def read(path, header=None):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        if header is not None and rows.fieldnames != header:
            raise ValueError(f"{path}: wrong header")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"{path}: malformed row")
            yield row


def models():
    return {(str(seed), arm): [] for seed in SEEDS for arm in ARMS}


def schedule(arm):
    yield "validation", 0
    yield "test", 0
    for update in range(1, UPDATES[arm] + 1):
        yield "train", update
        if update in PROBES or update == UPDATES[arm]:
            yield "validation", update
    yield "test", UPDATES[arm]
    yield "test-no-write", UPDATES[arm]


def finite_loss(row, column):
    value = float(row[column])
    if not (isfinite(value) and value >= 0.):
        raise ValueError(f"invalid {column} in {row}")
    return value


def validate(key, rows):
    _, arm = key
    if [(r["phase"], int(r["update"])) for r in rows] != list(schedule(arm)):
        raise ValueError(f"{key}: wrong phase schedule")
    fit = 0 if arm == "random" else 5632
    for r in rows:
        phase = r["phase"]
        if (
            int(r["fit_targets"]) != fit or int(r["joint_targets"]) != int(r["update"]) * 88
            or int(r["scored_targets"]) != (88 if phase == "train" else 1408)
        ):
            raise ValueError(f"{key}: wrong number of targets in {r}")
        nll = finite_loss(r, "nll")
        finite_loss(r, "seconds")
        if phase == "train":
            if any(r[k] != "NA" for k in METRICS):
                raise ValueError(f"{key}: evaluation metrics in a training row")
            continue
        verb = finite_loss(r, "verb_nll")
        other = finite_loss(r, "nonverb_nll")
        hits, restricted, paired, preferred, assigned, switched = map(int, (r[k] for k in METRICS[2:]))
        if (
            not isclose(nll * 22, verb + 21 * other, abs_tol=3e-8, rel_tol=0.)
            or not 0 <= 2 * paired <= hits <= restricted <= 64
            or not 0 <= preferred <= assigned <= 32
            or not 0 <= paired <= switched <= 32
        ):
            raise ValueError(f"{key}: mismatched metrics {r}")
    if fit + int(rows[-1]["joint_targets"]) != 90112:
        raise ValueError(f"{key}: different total target budget")


def archive(source, destination, model_keys):
    runs = {}
    for seed, arm in model_keys:
        records = list(read(source / f"{seed}-{arm}.tsv", HEADER))
        if any((row["seed"], row["arm"]) != (seed, arm) for row in records):
            raise ValueError(f"invalid metadata for {seed} {arm}")
        validate((seed, arm), records)
        runs[seed, arm] = records
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for rows in runs.values():
            writer.writerows(rows)


def audit(path, references):
    runs = models()
    for row in read(path, HEADER):
        runs[row["seed"], row["arm"]].append(row)
    for key, records in runs.items():
        validate(key, records)

    h97 = {
        (r["seed"], r["phase"], r["update"]): r
        for r in read(references / "h97-paired.tsv")
        if r["neurons"] == "1000" and r["mode"] == "fast" and r["weight"] == "0"
    }
    heads = {
        (r["seed"], r["fit"].lower(), r["split"]): r
        for r in read(references / "h97-head.tsv")
        if r["mode"] == "fast"
    }
    random_cells = 0
    for (seed, arm), rows in runs.items():
        if arm == "random":
            for r in rows:
                match = h97.get((seed, r["phase"], r["update"]))
                if match is None:
                    continue
                if r["nll"] != match["nll_or_objective"] or any(
                    r[k] != match[k] for k in METRICS if k != "nonverb_nll"
                ):
                    raise ValueError(f"baseline disagrees with H97 in {r}")
                random_cells += 1
        else:
            fit = "raw" if arm == "raw" else "all"
            for r in rows[:2]:
                match = heads[seed, fit, r["phase"]]
                if not isclose(float(r["nll"]), float(match["nll"]), abs_tol=5e-6):
                    raise ValueError(f"warm-start NLL differs from the native H97 fit in {r}")
                for present, prior in (("verbs", "hits"), ("paired", "paired"), ("verb_nll", "verb_nll")):
                    if not isclose(float(r[present]), float(match[prior]), abs_tol=5e-6):
                        raise ValueError(f"warm-start metrics differ from H97 in {r}")
    if random_cells != 3093:
        raise ValueError(f"incomplete H97 reference, {random_cells} matched rows")
    print(f"H97 random baseline, {random_cells} exactly matched rows")
    return runs


def check_fit_cost(path):
    header = ("seed fit targets steps nfev objective_targets export_seconds fit_seconds").split()
    seen = set()
    for r in read(path, header):
        seed, fit = int(r["seed"]), r["fit"]
        value = (seed, fit)
        if (
            seed not in SEEDS or fit not in ("all", "raw") or value in seen
            or int(r["targets"]) != 5632 or int(r["steps"]) < 1 or int(r["steps"]) > 300
            or int(r["nfev"]) <= int(r["steps"])
            or int(r["objective_targets"]) != int(r["nfev"]) * 5632
        ):
            raise ValueError(f"invalid fit cost {r}")
        seen.add(value)
        finite_loss(r, "export_seconds")
        finite_loss(r, "fit_seconds")
    if len(seen) != 6:
        raise ValueError("incomplete native head fit costs")


def report(runs):
    print("arm\tphase\tupdate\tnll\tverb_nll\tnonverb_nll\tverbs\tpaired\tassigned\tswitched")
    for arm in ARMS:
        group = [runs[str(seed), arm] for seed in SEEDS]
        for index, row in enumerate(group[0]):
            if row["phase"] == "train":
                continue
            cells = [rows[index] for rows in group]
            avg = [f"{mean(float(c[k]) for c in cells):.6f}" for k in ("nll", "verb_nll", "nonverb_nll")]
            sums = [sum(int(c[k]) for c in cells) for k in ("verbs", "paired", "assigned", "switched")]
            print(arm, row["phase"], row["update"], *avg, *sums, sep="\t")
    print("arm\tmedian_joint_train_seconds")
    for arm in ARMS:
        costs = [
            sum(float(r["seconds"]) for r in runs[str(seed), arm] if r["phase"] == "train")
            for seed in SEEDS
        ]
        print(arm, f"{median(costs):.6f}", sep="\t")
    print("seed\tpair_gain\tnll_change\tprimary_pass\tpairs_lost_from_initial_all\tnll_change_from_initial_all\tretained")
    for seed in map(str, SEEDS):
        cold, warm = runs[seed, "random"][-2], runs[seed, "all"][-2]
        initial = runs[seed, "all"][1]
        gain = int(warm["paired"]) - int(cold["paired"])
        change = float(warm["nll"]) - float(cold["nll"])
        lost = int(initial["paired"]) - int(warm["paired"])
        diff = float(warm["nll"]) - float(initial["nll"])
        print(seed, gain, f"{change:+.6f}", gain >= 4 and change <= .03,
              lost, f"{diff:+.6f}", lost <= 2 and diff <= -.05, sep="\t")


def report_regularized(path, source, runs, references):
    keys = [(str(seed), "all") for seed in SEEDS]
    cells = {key: [] for key in keys}
    if source:
        archive(source, path, cells)
    for row in read(path, HEADER):
        cells[row["seed"], row["arm"]].append(row)
    for key, rows in cells.items():
        validate(key, rows)
    starts = {
        row["seed"]: row for row in read(references / "h98-regularization.tsv")
        if row["penalty"] == "1e-6"
    }
    for seed, arm in keys:
        initial, _, _, after = cells[seed, arm][:4]
        reference = starts[seed]
        if (
            initial["paired"] != reference["paired"]
            or not isclose(float(initial["nll"]), float(reference["initial_nll"]), abs_tol=5e-6)
            or not isclose(float(after["nll"]), float(reference["joint_update_nll"]), abs_tol=5e-6)
        ):
            raise ValueError(f"{seed}: regularized training starts from the wrong fit")

    print("seed\tregularized_start_pairs\tend_pairs\tpair_gain_vs_random\tend_nll\tnll_difference_vs_random")
    for seed, arm in keys:
        rows = cells[seed, arm]
        initial, end = rows[1], rows[-2]
        cold = runs[seed, "random"][-2]
        gain = int(end["paired"]) - int(cold["paired"])
        change = float(end["nll"]) - float(cold["nll"])
        print(seed, initial["paired"], end["paired"], gain, end["nll"], f"{change:+.6f}", sep="\t")
    print("phase\tupdate\tnll\tverb_nll\tnonverb_nll\tverbs\tpaired\tassigned\tswitched")
    for index, row in enumerate(cells[keys[0]]):
        if row["phase"] == "train":
            continue
        group = [rows[index] for rows in cells.values()]
        avg = [f"{mean(float(c[k]) for c in group):.6f}" for k in ("nll", "verb_nll", "nonverb_nll")]
        sums = [sum(int(c[k]) for c in group) for k in ("verbs", "paired", "assigned", "switched")]
        print(row["phase"], row["update"], *avg, *sums, sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--cost", type=Path, default=Path("docs/benchmarks/h98-fit.tsv"))
    parser.add_argument("--regularized", type=Path, help="optional archive for the exploratory 1e-6 run")
    parser.add_argument("--regularized-source", type=Path, help="directory with the three 1e-6 logs")
    args = parser.parse_args()
    if args.archive:
        archive(args.archive, args.data, models())
    if args.regularized_source and not args.regularized:
        parser.error("--regularized-source requires --regularized")
    check_fit_cost(args.cost)
    references = Path(__file__).resolve().parents[1]
    runs = audit(args.data, references)
    report(runs)
    if args.regularized:
        report_regularized(args.regularized, args.regularized_source, runs, references)
