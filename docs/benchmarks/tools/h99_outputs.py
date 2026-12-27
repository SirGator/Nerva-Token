"""Verify H99 exposure, full-vocabulary results and graph intervention budgets."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median

HEADER = ("neurons seed arm phase update train_targets readout edges plastic blocked learned "
          "decoder_values scored nll verb_nll verbs restricted paired preferred assigned switched "
          "free_verbs free_pairs free_endings seconds peak_rss_kib").split()
METRICS = HEADER[13:24]
SEEDS = range(13501, 13504)
MAIN = ("a", "a32", "b", "b0", "c", "c0")
MAIN_RUNS = {(1000, seed, arm): 1024 for seed in SEEDS for arm in MAIN}
MAIN_RUNS.update({(10000, 13501, arm): 256 for arm in ("a", "b", "c")})
LOOPS = ("b-loop", "b-loop0", "c-loop", "c-loop0")
LOOP_RUNS = {(1000, seed, arm): 512 for seed in SEEDS for arm in LOOPS}
PAIRED = ("a-pair", "b-pair", "c-pair")
PAIRED_RUNS = {(1000, seed, arm): 1024 for seed in SEEDS for arm in PAIRED}


def read(path, header=None):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        if header is not None and rows.fieldnames != header:
            raise ValueError(f"{path}: wrong header")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"{path}: malformed row")
            yield row


def key_of(row):
    return int(row["neurons"]), int(row["seed"]), row["arm"]


def schedule(arm, total):
    yield "build", 0
    yield "validation", 0
    yield "test", 0
    for update in range(1, total + 1):
        yield "train", update
        if update % (total // 4) == 0:
            yield "validation", update
    yield "test", total
    yield "test-no-write", total
    yield "rollout", total
    if arm in ("b", "c", "b-loop", "c-loop", "b-pair", "c-pair"):
        yield "test-cut", total


def finite(row, keys):
    return all(math.isfinite(float(row[k])) and float(row[k]) >= 0. for k in keys)


def validate(key, rows, models):
    width, _, arm = key
    total = models[key]
    if [(r["phase"], int(r["update"])) for r in rows] != list(schedule(arm, total)):
        raise ValueError(f"{key}: incomplete or incorrect schedule")
    readout = width // 4 if arm in ("a", "a-pair") else 135 if arm.startswith("b") else 32
    added = readout if arm in LOOPS else 0
    decoder = 135 * (readout + 1)
    for r in rows:
        phase = r["phase"]
        blocked, plastic = int(r["blocked"]), int(r["plastic"])
        original_cut = arm in ("b0", "c0") or phase == "test-cut" and arm in ("b", "c", "b-pair", "c-pair")
        loop_cut = arm in ("b-loop0", "c-loop0") or phase == "test-cut" and arm in LOOPS
        if original_cut:
            expected = (1890 if arm.startswith("b") else 512) if width == 1000 else 16 * readout
        else:
            expected = added if loop_cut else 0
        learned = plastic + 135 * (width // 4 + 1) + 2 + (decoder if arm.startswith("a") else 0)
        if (
            int(r["train_targets"]) != 88 * int(r["update"])
            or int(r["readout"]) != readout or int(r["decoder_values"]) != decoder
            or int(r["edges"]) != 16 * width + added
            or plastic != 16 * width - (expected if original_cut else 0)
            or blocked != expected or int(r["learned"]) != learned
            or not finite(r, ("seconds",)) or int(r["peak_rss_kib"]) <= 0
        ):
            raise ValueError(f"{key}: invalid resource counts in {r}")
        if phase in ("build", "train"):
            if phase == "build":
                ok = int(r["scored"]) == 0 and r["nll"] == "NA"
            else:
                ok = int(r["scored"]) == 88 and finite(r, ("nll",))
            ok &= all(r[k] == "NA" for k in METRICS[1:])
        elif phase == "rollout":
            hits, pairs, endings = (int(r[k]) for k in METRICS[-3:])
            ok = (int(r["scored"]) == 64 and 0 <= 2 * pairs <= hits <= 64
                  and 0 <= endings <= 64 and all(r[k] == "NA" for k in METRICS[:-3]))
        else:
            hits, restricted, paired, preferred, assigned, switched = map(int, (r[k] for k in METRICS[2:8]))
            ok = (int(r["scored"]) == 1408 and finite(r, ("nll", "verb_nll"))
                  and 0 <= 2 * paired <= hits <= restricted <= 64
                  and 0 <= preferred <= assigned <= 32 and 0 <= paired <= switched <= 32
                  and all(r[k] == "NA" for k in METRICS[-3:]))
        if not ok:
            raise ValueError(f"{key}: invalid evaluation row {r}")


def archive(source, destination, models):
    all_rows = []
    for key in models:
        path = source / ("-".join(map(str, key)) + ".tsv")
        rows = list(read(path, HEADER))
        if any(key_of(r) != key for r in rows):
            raise ValueError(f"{path}: wrong run metadata")
        validate(key, rows, models)
        all_rows.extend(rows)
    with destination.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)


def audit(path, models):
    runs = {key: [] for key in models}
    for r in read(path, HEADER):
        runs[key_of(r)].append(r)
    for key, rows in runs.items():
        validate(key, rows, models)
    return runs


def check_reference(runs, reference, weight):
    base = {
        (int(r["neurons"]), int(r["seed"]), r["phase"], r["update"]): r
        for r in read(reference)
        if r["mode"] == "fast" and r["weight"] == str(weight)
    }
    checked = 0
    for (width, seed, arm), rows in runs.items():
        if arm not in ("a", "a-pair"):
            continue
        for r in rows:
            if r["phase"] in ("build", "rollout"):
                continue
            match = base[width, seed, r["phase"], r["update"]]
            if (r["nll"] != match["nll_or_objective"]
                    or any(r[k] != match[k] for k in METRICS[1:8])):
                raise ValueError(f"baseline disagrees with H97 in {r}")
            checked += 1
    print(f"H97 baseline exact at {checked} rows")


def check_zero_loops(runs, baseline):
    refs = {
        (r["seed"], r["arm"], r["phase"], r["update"]): r
        for r in read(baseline, HEADER)
        if r["neurons"] == "1000" and r["arm"] in ("b", "c")
    }
    checked = 0
    for (width, seed, arm), rows in runs.items():
        if not arm.endswith("0"):
            continue
        for r in rows:
            if r["phase"] in ("build", "rollout"):
                continue
            ref = refs.get((str(seed), arm[0], r["phase"], r["update"]))
            if ref is None:
                continue
            if any(r[k] != ref[k] for k in METRICS):
                raise ValueError(f"{width} {seed} {arm}: zero-loop control disagrees with main run")
            checked += 1
    print(f"Zero-amplitude controls exact at {checked} rows")


def final(rows, phase):
    return next(r for r in reversed(rows) if r["phase"] == phase)


def report(runs, baseline, mode):
    print("neurons\tarm\tnll\tverb_nll\tverbs\tpaired\tassigned\tcut_nll\tcut_pairs"
          "\tno_write_pairs\tfree_verbs\tfree_pairs\tfree_endings\tmedian_train_s\tpeak_gib")
    for width, arm in dict.fromkeys((w, a) for w, _, a in runs):
        group = [rows for (w, _, a), rows in runs.items() if (w, a) == (width, arm)]
        scored = [final(rows, "test") for rows in group]
        cut = [rows[-1] for rows in group if rows[-1]["phase"] == "test-cut"]
        no_write = [final(rows, "test-no-write") for rows in group]
        free = [final(rows, "rollout") for rows in group]
        costs = [sum(float(r["seconds"]) for r in rows if r["phase"] == "train") for rows in group]
        avg = [f"{mean(float(r[k]) for r in scored):.6f}" for k in ("nll", "verb_nll")]
        sums = [sum(int(r[k]) for r in scored) for k in ("verbs", "paired", "assigned")]
        free_sums = [sum(int(r[k]) for r in free) for k in METRICS[-3:]]
        cut_columns = (f"{mean(float(r['nll']) for r in cut):.6f}", sum(int(r["paired"]) for r in cut)) if cut else ("NA", "NA")
        peak = max(int(r["peak_rss_kib"]) for rows in group for r in rows) / 1024**2
        print(width, arm, *avg, *sums, *cut_columns, sum(int(r["paired"]) for r in no_write),
              *free_sums, f"{median(costs):.5f}", f"{peak:.5f}", sep="\t")

    print("seed\tarm\tpairs_delta\tnll_change\tgain_without_nll_penalty\tpairs_lost_when_cut")
    for seed in SEEDS:
        alternatives = {"main": ("b", "c"), "loops": ("b-loop", "c-loop"), "paired": PAIRED}
        for arm in alternatives[mode]:
            control = {"main": "a", "loops": arm + "0", "paired": arm[0]}[mode]
            rows = runs[1000, seed, arm]
            ref, score = final(baseline[1000, seed, control], "test"), final(rows, "test")
            delta = int(score["paired"]) - int(ref["paired"])
            diff = float(score["nll"]) - float(ref["nll"])
            loss = int(score["paired"]) - int(final(rows, "test-cut")["paired"]) if arm != "a-pair" else "NA"
            success = delta >= 3 if mode == "loops" else delta >= 4 and diff <= .03
            print(seed, arm, delta, f"{diff:+.6f}", success, loss, sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--archive", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--loops", action="store_true")
    modes.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    mode = "loops" if args.loops else "paired" if args.paired else "main"
    models = {"loops": LOOP_RUNS, "paired": PAIRED_RUNS, "main": MAIN_RUNS}[mode]
    if args.archive:
        archive(args.archive, args.data, models)
    runs = audit(args.data, models)
    references = Path(__file__).resolve().parents[1]
    if args.loops:
        check_zero_loops(runs, references / "h99-outputs.tsv")
    else:
        check_reference(runs, references / "h97-paired.tsv", 16 if args.paired else 0)
    baseline = audit(references / "h99-outputs.tsv", MAIN_RUNS) if args.paired else runs
    report(runs, baseline, mode)
