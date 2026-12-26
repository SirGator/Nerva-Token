"""Audit H82 local writing times and compare paired recall under fixed stimuli."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
from itertools import product
from pathlib import Path

from h75_report import PARTS, RATES, controlled, parse, tab, write_delta

SEEDS = range(11101, 11111)
CONDITIONS = (("Immediate", 0), ("Mixed", 64), ("Periodic", 64))
BASE = ("Rect", 0)
CONTROLS = ("End", "Half", "Late")
DESIGN = (*product(("Rect", "Overlap"), (0, 1), ("End", "Local")),
          *((*BASE, mode) for mode in ("Half", "Late", "Fast")))
PHASES = ("p1", "p2", "p3", "p4")
HEADER = "seed pulse inhibit mode kind delay trials kept corrected spared all distinct h_rms s_rms events p1 p2 p3 p4 changed write scale".split()


def audit(row):
    n = 60 if row["kind"] == "Immediate" else 120
    if (row["trials"] != n or row["events"] != n * (4 * (10 + row["delay"]) + 4)
            or any(not 0 <= row[m] <= n for m in RATES) or row["s_rms"] > Decimal("1.8")):
        raise ValueError("invalid counts or trace distance")
    parts = [row[m] for m in PARTS]
    if not sum(parts) - 2 * n <= row["all"] <= min(parts):
        raise ValueError("inconsistent joint successes")
    capacity = row["events"] * 2048
    phases = tuple(row[m] for m in PHASES)
    if any(not 0 <= p <= capacity for p in phases) or not 0 <= row["changed"] <= sum(phases):
        raise ValueError("invalid phase or change count")
    if (row["mode"] == "End" and phases != (0, 0, 0, capacity)
            or row["mode"] == "Half" and phases != (0, capacity, 0, 0)):
        raise ValueError("invalid fixed phase")
    if row["scale"] > 1 or ((row["pulse"], row["inhibit"], row["mode"]) == (*BASE, "End")
                            and row["scale"] != Decimal("0.5")):
        raise ValueError("invalid scale")


def read(path):
    rows, scales = {}, {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != HEADER:
            raise ValueError(f"{path}: wrong header")
        for raw in reader:
            try:
                if None in raw or None in raw.values():
                    raise ValueError("wrong column count")
                row = {m: v if m in ("pulse", "mode") else parse(m, v) for m, v in raw.items()}
                key = tuple(row[m] for m in HEADER[:6])
                if key in rows:
                    raise ValueError(f"duplicate {key}")
                audit(row)
                if scales.setdefault(key[:4], row["scale"]) != row["scale"]:
                    raise ValueError("scale changed")
                rows[key] = row
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    expected = {(seed, *arm, *case) for seed, arm, case in product(SEEDS, DESIGN, CONDITIONS)}
    if expected != rows.keys():
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    return rows


def passes(rows, seed, control):
    for kind in ("Mixed", "Periodic"):
        test, ref = (rows[seed, *BASE, m, kind, 64] for m in ("Local", control))
        n = ref["trials"]
        if (100 * (test["all"] - ref["all"]) < 2 * n or not controlled(test, ref)
                or any(100 * (test[m] - ref[m]) < -n for m in PARTS)):
            return False
    return True


def totals(rows, arm, case):
    cells = [rows[s, *arm, *case] for s in SEEDS]
    fields = ("trials", *RATES, "events", *PHASES, "changed", "write")
    sums = {m: sum(r[m] for r in cells) for m in fields}
    for m in ("h_rms", "s_rms", "scale"):
        sums[m] = sum(r[m] for r in cells) / len(cells)
    return sums


def report(rows):
    tab("kind", "delay", "pulse", "inhibit", "mode", "trials", *RATES,
        *(m + "_pct" for m in RATES), "h_rms", "s_rms", "events", *PHASES, "changed",
        "changed_pct_updates", "write", "mean_scale", "write_delta_pct_vs_rect0_end", "write_ok_graphs")
    for case in CONDITIONS:
        baseline = (*BASE, "End")
        ref = totals(rows, baseline, case)
        for arm in DESIGN:
            c = totals(rows, arm, case)
            ok = sum(controlled(rows[s, *arm, *case], rows[s, *baseline, *case]) for s in SEEDS)
            updates = sum(c[m] for m in PHASES)
            tab(*case, *arm, c["trials"], *(c[m] for m in RATES),
                *(f'{100*c[m]/c["trials"]:.3f}' for m in RATES),
                f'{c["h_rms"]:.9g}', f'{c["s_rms"]:.9g}', c["events"], *(c[m] for m in PHASES),
                c["changed"], f'{100*c["changed"]/updates:.3f}' if updates else "n/a",
                f'{c["write"]:.6f}', c["scale"], write_delta(c, ref), ok)
    tab("recall_64_both", "graphs", "decision", "passing_seeds")
    passing = {mode: {s for s in SEEDS if passes(rows, s, mode)} for mode in CONTROLS}
    passing["joint"] = set.intersection(*passing.values())
    for mode, seeds in passing.items():
        tab("Local/" + mode, f"{len(seeds)}/10", "pass" if len(seeds) >= 8 else "fail",
            ",".join(map(str, sorted(seeds))) or "-")
    tab("kind", "delay", "contrast", *(m + "_pp" for m in RATES))
    for case in CONDITIONS[1:]:
        # Equal trial counts. Interaction = (Overlap1 - Overlap0) - (Rect1 - Rect0).
        contrasts = {"Fast-Local": [(*BASE, "Fast"), (*BASE, "Local")]}
        for mode in ("End", "Local"):
            contrasts[mode + "_interaction"] = list(product(("Overlap", "Rect"), (1, 0), (mode,)))
        for name, arms in contrasts.items():
            groups = [totals(rows, arm, case) for arm in arms]
            effects = [sum(k * c[m] for k, c in zip((1, -1, -1, 1), groups)) for m in RATES]
            tab(*case, name, *(f'{100*x/groups[0]["trials"]:.3f}' for x in effects))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    report(read(parser.parse_args().data))


if __name__ == "__main__":
    main()
