"""Verify the H100 Fast input experiments and select a fixed interface on validation."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median

HEADER = ("neurons seed arm inputs edges learned drive_l2 drive_peak drive_active phase update "
          "train_targets scored nll verb_nll verbs restricted paired preferred assigned switched "
          "free_verbs free_pairs free_endings feature_start_rms feature_drift seconds peak_rss_kib").split()
METRICS = HEADER[13:26]
SEEDS = range(13501, 13504)
FIXED = ("b", "b-unit", "c", "d", "e", "f")
MODELS = {(1000, seed, arm): 1024 for seed in SEEDS for arm in ("a", *FIXED)}
MODELS.update({(1000, 13501, arm): 1024 for arm in ("d-high", "f-high")})
MODELS.update({(10000, 13501, arm): 128 for arm in ("a", "b", "c")})


def read(path, header=None):
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file, delimiter="\t")
        if header is not None and rows.fieldnames != header:
            raise ValueError(f"{path}: wrong header")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"{path}: malformed row")
            yield row


def key_of(row):
    return int(row["neurons"]), int(row["seed"]), row["arm"]


def schedule(total):
    yield "build", 0
    yield "validation", 0
    yield "test", 0
    for update in range(1, total + 1):
        yield "train", update
        if update == 1 or update % (total // 4) == 0:
            yield "validation", update
    for phase in ("test", "test-no-write", "rollout", "input-drift"):
        yield phase, total


def finite(row, keys):
    return all(math.isfinite(float(row[k])) and float(row[k]) >= 0. for k in keys)


def validate(key, rows, models):
    size, _, arm = key
    if [(r["phase"], int(r["update"])) for r in rows] != list(schedule(models[key])):
        raise ValueError(f"{key}: wrong phase schedule")
    static = rows[0]
    inputs = size // 4 + 1
    joint = size * 16 + 2
    learned = joint + (0 if arm.endswith("+out") else 135 * (size // 4 + 1))
    if arm == "a":
        learned += 135 * inputs
    if int(static["inputs"]) != inputs or int(static["edges"]) != 16 * size or int(static["learned"]) != learned:
        raise ValueError(f"{key}: wrong parameter counts")
    if not finite(static, ("drive_peak", "drive_l2", "drive_active")):
        raise ValueError(f"{key}: nonfinite input statistics")
    for r in rows:
        phase = r["phase"]
        if (
            any(r[k] != static[k] for k in HEADER[3:9])
            or int(r["train_targets"]) != int(r["update"]) * 88
            or not finite(r, ("seconds",)) or int(r["peak_rss_kib"]) <= 0
        ):
            raise ValueError(f"{key}: inconsistent data or resource counts")
        if phase in ("build", "train"):
            ok = int(r["scored"]) == (88 if phase == "train" else 0)
            ok &= finite(r, ("nll",)) if phase == "train" else r["nll"] == "NA"
            ok &= all(r[k] == "NA" for k in METRICS[1:])
        elif phase == "input-drift":
            ok = (int(r["scored"]) == 0 and finite(r, ("feature_drift",))
                  and (arm == "a" or float(r["feature_drift"]) == 0.)
                  and all(r[k] == "NA" for k in METRICS[:-1]))
        elif phase == "rollout":
            hits, pairs, endings = (int(r[k]) for k in ("free_verbs", "free_pairs", "free_endings"))
            ok = (int(r["scored"]) == 64 and 0 <= 2 * pairs <= hits <= 64
                  and 0 <= endings <= 64 and all(r[k] == "NA" for k in (*METRICS[:8], *METRICS[-2:])))
        else:
            hits, restricted, paired, preferred, assigned, switched = map(int, (r[k] for k in METRICS[2:8]))
            ok = (int(r["scored"]) == 1408 and finite(r, ("nll", "verb_nll"))
                  and 0 <= 2 * paired <= hits <= restricted <= 64
                  and 0 <= preferred <= assigned <= 32 and 0 <= paired <= switched <= 32
                  and all(r[k] == "NA" for k in METRICS[8:11]))
            if phase == "validation":
                ok &= (finite(r, METRICS[-2:]) and float(r["feature_start_rms"]) > 0.
                       and (int(r["update"]) > 0 or float(r["feature_drift"]) == 0.))
            else:
                ok &= all(r[k] == "NA" for k in METRICS[-2:])
        if not ok:
            raise ValueError(f"{key}: invalid {phase} row {r}")


def archive(source, destination, models):
    all_rows = []
    for key in models:
        path = source / ("-".join(map(str, key)) + ".tsv")
        rows = list(read(path, HEADER))
        if any(key_of(r) != key for r in rows):
            raise ValueError(f"{path}: wrong run metadata")
        validate(key, rows, models)
        all_rows.extend(rows)
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)


def audit(path, models):
    runs = {key: [] for key in models}
    for r in read(path, HEADER):
        runs[key_of(r)].append(r)
    for key, rows in runs.items():
        validate(key, rows, models)
    return runs


def last(rows, phase):
    return next(r for r in reversed(rows) if r["phase"] == phase)


def check_reference(runs, path):
    reference = {
        (r["neurons"], r["seed"], r["phase"], r["update"]): r
        for r in read(path)
        if r["arm"] == "a"
    }
    checked = 0
    for (_, _, arm), rows in runs.items():
        if arm != "a":
            continue
        for row in rows:
            ref = reference.get(tuple(row[k] for k in ("neurons", "seed", "phase", "update")))
            if ref is None:
                continue
            if any(row[k] != ref[k] for k in METRICS[:11]):
                raise ValueError(f"A disagrees with H99 at {row}")
            checked += 1
    if checked != 3235:
        raise ValueError(f"unexpected H99 overlap: {checked}")
    print(f"H99 reference exact at {checked} shared rows")
    comparable = tuple(METRICS[:8])
    for size, seed in {(n, s) for n, s, a in runs if a == "a"}:
        a, b = runs[size, seed, "a"], runs[size, seed, "b"]
        for ra, rb in zip(a[:4], b[:4]):
            if any(ra[k] != rb[k] for k in (*HEADER[6:9], *comparable)):
                raise ValueError(f"{size} {seed}: A and B have different starts")


def choose(runs):
    scores = {}
    for arm in ("a", *FIXED):
        validation = [last(runs[1000, seed, arm], "validation") for seed in SEEDS]
        scores[arm] = (sum(int(v["paired"]) for v in validation), mean(float(v["nll"]) for v in validation))
    eligible = [arm for arm in FIXED if scores[arm][1] <= scores["a"][1] + .03]
    return min(eligible, key=lambda a: (-scores[a][0], scores[a][1])) if eligible else min(FIXED, key=lambda a: scores[a][1])


def check_interfaces(runs, baseline, chosen):
    if choose(baseline) != chosen:
        raise ValueError(f"{chosen}: input was not selected by the validation rule")
    for seed in SEEDS:
        reference = baseline[1000, seed, chosen]
        for suffix in ("out", "pair"):
            candidate = runs[1000, seed, chosen + "+" + suffix]
            if any(candidate[0][k] != reference[0][k] for k in HEADER[6:9]):
                raise ValueError(f"{seed} {suffix}: input code changed")
        for matched, candidate in zip(reference[1:4], runs[1000, seed, chosen + "+pair"][1:4]):
            if matched["phase"] != "train" and any(candidate[k] != matched[k] for k in METRICS):
                raise ValueError(f"{seed}: pair objective changed the initial model")


def report(runs):
    print("neurons\tarm\tnll\tverb_nll\tverbs\tpairs\tassigned\tno_write_pairs\tfree_verbs\tfree_pairs\t"
          "free_endings\tval_nll\tval_pairs\tstart_rms\tdrift_one\tdrift_final\tdrift_relative\t"
          "input_drift_rms\tdrive_l2\tmedian_train_seconds\tpeak_gib")
    for size, arm in dict.fromkeys((n, a) for n, _, a in runs):
        group = [rows for (n, _, a), rows in runs.items() if (n, a) == (size, arm)]
        scored = [last(rows, "test") for rows in group]
        free = [last(rows, "rollout") for rows in group]
        early = [next(r for r in rows if r["phase"] == "validation" and r["update"] == "1") for rows in group]
        val = [last(rows, "validation") for rows in group]
        count = lambda rows, k: sum(int(r[k]) for r in rows)
        avg = lambda rows, k: mean(float(r[k]) for r in rows)
        duration = median(sum(float(r["seconds"]) for r in rows if r["phase"] == "train") for rows in group)
        peak = max(int(r["peak_rss_kib"]) for rows in group for r in rows) / 1024**2
        print(size, arm, f"{avg(scored, 'nll'):.6f}", f"{avg(scored, 'verb_nll'):.6f}",
              *(count(scored, k) for k in ("verbs", "paired", "assigned")),
              count([last(rows, "test-no-write") for rows in group], "paired"),
              *(count(free, k) for k in ("free_verbs", "free_pairs", "free_endings")),
              f"{avg(val, 'nll'):.6f}", count(val, "paired"),
              f"{avg(val, 'feature_start_rms'):.6f}", f"{avg(early, 'feature_drift'):.6f}",
              f"{avg(val, 'feature_drift'):.6f}",
              f"{mean(float(r['feature_drift']) / float(r['feature_start_rms']) for r in val):.6f}",
              f"{avg([rows[-1] for rows in group], 'feature_drift'):.9f}",
              f"{avg(val, 'drive_l2'):.6f}", f"{duration:.5f}", f"{peak:.5f}", sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--combo", choices=FIXED)
    args = parser.parse_args()
    models = MODELS if not args.combo else {
        (1000, seed, args.combo + "+" + arm): 1024
        for seed in SEEDS for arm in ("out", "pair")
    }
    if args.archive:
        archive(args.archive, args.data, models)
    runs = audit(args.data, models)
    if args.select:
        print(choose(runs))
    else:
        references = Path(__file__).resolve().parents[1]
        if args.combo:
            baseline = audit(references / "h100-inputs.tsv", MODELS)
            check_interfaces(runs, baseline, args.combo)
        else:
            check_reference(runs, references / "h99-outputs.tsv")
        report(runs)
