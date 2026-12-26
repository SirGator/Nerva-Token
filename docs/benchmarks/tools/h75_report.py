"""Audit H75–H81 trajectory controls and summarize recall and optional book data."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
from itertools import product
from math import isfinite
from pathlib import Path

from h70_read_books import BASE, reference

SEEDS = range(10101, 10111)
ARMS = "ABCDEF"
COMPARISONS = ("CB", "DC", "EC", "FC")
CONTROL = dict(COMPARISONS)
CONDITIONS = (("Immediate", 0), ("Mixed", 16), ("Mixed", 64),
              ("Periodic", 16), ("Periodic", 64))
MODELS = tuple(product((37, 91), (55, 16)))
RECALL = "seed arm kind delay trials kept corrected spared all pairs distinct h_rms s_rms events early write scale threshold".split()
BOOKS = "seed book passage arm k scale threshold targets nll early write unique".split()
PARTS = ("kept", "corrected", "spared")
RATES = (*PARTS, "all", "distinct")


def parse(field, text):
    if field in ("arm", "kind"):
        return text
    if field in ("write", "scale", "threshold", "h_rms", "s_rms", "nll"):
        value = Decimal(text)
        if not value.is_finite() or not isfinite(value) or value < 0:
            raise ValueError(f"invalid {field}")
        return value
    return int(text)


def audit(row, books):
    if row["scale"] > 1 or row["threshold"] > Decimal("3.4028235e38"):
        raise ValueError("invalid calibration")
    if row["arm"] in ("A", "B") and (row["scale"] != 1 or row["threshold"] != 0):
        raise ValueError("invalid reference calibration")
    events = row["targets" if books else "events"]
    if not 0 <= row["early"] <= (events if row["arm"] == "F" else 0):
        raise ValueError("invalid early count")
    if books:
        if row["k"] < 2 or row["targets"] != 128 or not 1 <= row["unique"] <= 64:
            raise ValueError("invalid book counts")
        return
    n = 60 if row["kind"] == "Immediate" else 120
    if (row["trials"] != n or row["pairs"] != n or events != n * (4 * (10 + row["delay"]) + 4)
            or any(not 0 <= row[m] <= n for m in RATES) or row["s_rms"] > Decimal("1.8")):
        raise ValueError("invalid recall counts or trace distance")
    parts = [row[m] for m in PARTS]
    if not sum(parts) - 2 * n <= row["all"] <= min(parts):
        raise ValueError("inconsistent joint successes")


def read(path, books=False):
    header = BOOKS if books else RECALL
    keys = [(*model, p) for model in MODELS for p in range(4)] if books else [
        (s, *condition) for s in SEEDS for condition in CONDITIONS]
    rows, calibration, steps = {}, {}, {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != header:
            raise ValueError(f"{path}: wrong header")
        for raw in reader:
            try:
                if None in raw or None in raw.values():
                    raise ValueError("wrong column count")
                row = {m: parse(m, text) for m, text in raw.items()}
                seed, arm = row["seed"], row["arm"]
                case = (seed, row["book"], row["passage"]) if books else (seed, row["kind"], row["delay"])
                key = (*case, arm)
                if key in rows:
                    raise ValueError(f"duplicate {key}")
                audit(row, books)
                cfg = (row["scale"], row["threshold"])
                if calibration.setdefault((seed, row.get("book"), arm), cfg) != cfg:
                    raise ValueError("calibration changed")
                if books and steps.setdefault(seed, row["k"]) != row["k"]:
                    raise ValueError("model step count changed")
                rows[key] = row
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    expected = {(*case, arm) for case in keys for arm in ARMS}
    if expected != rows.keys():
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    prior = reference(MODELS) if books else None
    same = ("scale", "threshold", "write") + (() if books else ("h_rms", "s_rms"))
    for case in keys:
        a, b, c, f = (rows[(*case, arm)] for arm in "ABCF")
        if dict(a, arm="B") != b:
            raise ValueError(f"{case}: A/B mismatch")
        if any(c[m] != f[m] for m in same):
            raise ValueError(f"{case}: C/F mismatch")
        if books and a["nll"] != Decimal(f'{prior[case][BASE.index("learned")]:.9f}'):
            raise ValueError(f"{case}: NLL differs from H70-D learned")
    return rows


def controlled(test, ref):
    return 10 * abs(test["write"] - ref["write"]) <= ref["write"]


def passes(rows, seed, comparison):
    for kind in ("Mixed", "Periodic"):
        test, ref = (rows[seed, kind, 64, arm] for arm in comparison)
        n = ref["trials"]
        if (100 * (test["all"] - ref["all"]) < 2 * n or not controlled(test, ref)
                or any(100 * (test[m] - ref[m]) < -n for m in PARTS)):
            return False
    return True


def totals(cells):
    cells = list(cells)
    books = "nll" in cells[0]
    counts = ("targets",) if books else ("trials", *RATES, "pairs", "events")
    means = ("nll", "unique") if books else ("h_rms", "s_rms")
    sums = {m: sum(r[m] for r in cells) for m in (*counts, "early", "write")}
    # All rows within a condition have the same number of trials or targets.
    return dict(sums, **{m: sum(r[m] for r in cells) / len(cells) for m in means})


def write_delta(test, ref):
    if not ref["write"]:
        return "n/a" if test["write"] else "0"
    return f'{100 * (test["write"] - ref["write"]) / ref["write"]:.3f}'


def tab(*values):
    print(*values, sep="\t")


def recall_report(rows):
    tab("kind", "delay", "arm", "trials", "pairs", *RATES, *(m + "_pct" for m in RATES),
        "h_rms", "s_rms", "events", "early", "early_pct", "steps", "edge_writes",
        "write", "control", "write_delta_pct", "write_ok_graphs")
    for kind, delay in CONDITIONS:
        sums = {a: totals(rows[s, kind, delay, a] for s in SEEDS) for a in ARMS}
        for arm, row in sums.items():
            ref = CONTROL.get(arm, "A")
            n, events = row["trials"], row["events"]
            ok = sum(controlled(rows[s, kind, delay, arm], rows[s, kind, delay, ref]) for s in SEEDS)
            tab(kind, delay, arm, n, row["pairs"], *(row[m] for m in RATES), *(f"{100*row[m]/n:.3f}" for m in RATES),
                f'{row["h_rms"]:.9g}', f'{row["s_rms"]:.9g}', events, row["early"],
                f'{100*row["early"]/events:.3f}', 4 * events, 2048 * events * (1 if arm in "AB" else 4),
                f'{row["write"]:.6f}', ref, write_delta(row, sums[ref]), ok)
    tab("recall_64_both", "graphs", "decision", "passing_seeds")
    for comp in COMPARISONS:
        passing = [s for s in SEEDS if passes(rows, s, comp)]
        tab("/".join(comp), f"{len(passing)}/10", "pass" if len(passing) >= 8 else "fail",
            ",".join(map(str, passing)) or "-")


def book_report(rows):
    tab("seed", "book", "arm", "k", "targets", "nll", "mean_unique", "early", "early_pct",
        "write", "control", "write_delta_pct", "write_ok", "nll_delta", "pass")
    passed = dict.fromkeys(COMPARISONS, 0)
    for seed, book in MODELS:
        sums = {a: totals(rows[seed, book, p, a] for p in range(4)) for a in ARMS}
        for arm, test in sums.items():
            ref = CONTROL.get(arm, "A")
            delta = test["nll"] - sums[ref]["nll"]
            write_ok = controlled(test, sums[ref])
            ok = delta <= Decimal("-0.01") and write_ok
            if arm in CONTROL:
                passed[arm + ref] += int(ok)
            tab(seed, book, arm, rows[seed, book, 0, arm]["k"], test["targets"], f'{test["nll"]:.11f}', test["unique"],
                test["early"], f'{100*test["early"]/test["targets"]:.3f}', f'{test["write"]:.6f}',
                ref, write_delta(test, sums[ref]), int(write_ok), f"{delta:.11f}", int(ok) if arm in CONTROL else "-")
    tab("language", "model_books", "decision")
    for comp, count in passed.items():
        tab("/".join(comp), f"{count}/4", "pass" if count == 4 else "fail")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recall", type=Path)
    parser.add_argument("books", type=Path, nargs="?")
    args = parser.parse_args()
    recall = read(args.recall)
    books = read(args.books, books=True) if args.books else None
    recall_report(recall)
    if books:
        book_report(books)


if __name__ == "__main__":
    main()
