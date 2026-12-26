"""Audit H83 paired recall, reporting fitted and frozen Fast heads separately."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
from itertools import product
from pathlib import Path

from h75_report import PARTS, controlled, parse, tab, write_delta

SEEDS = range(11401, 11411)
MODES = ("End", "Fast", "Predict", "Mirror")
CONTROLS = ("Fast", "Mirror")
CONDITIONS = tuple(product(("Mixed", "Periodic"), ("Regular", "Varied")))
RATES = (*PARTS, "all")
FIELDS = (*RATES, *("frozen_" + m for m in RATES))
HEADER = ["seed", "mode", "kind", "time", "trials", "ticks", "scale", "write", *FIELDS]
PROBE = "seed kind pairs missing confirm correct rank2".split()
KINDS = ("Immediate", "Mixed", "Periodic")


def audit(row):
    n = row["trials"]
    if n != 120 or row["ticks"] != 144000 or row["write"] <= 0:
        raise ValueError("invalid trial count, ticks or write amount")
    if not 0 < row["scale"] <= 1 or (row["mode"] == "End" and row["scale"] != Decimal("0.5")):
        raise ValueError("invalid scale")
    for prefix in ("", "frozen_"):
        parts = [row[prefix + m] for m in PARTS]
        if not (max(parts) <= n and max(0, sum(parts) - 2 * n) <= row[prefix + "all"] <= min(parts)):
            raise ValueError(f"inconsistent {prefix}all or component counts")
    if row["mode"] == "Fast" and any(row[m] != row["frozen_" + m] for m in RATES):
        raise ValueError("Fast heads differ")


def cells(path, header):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != header:
            raise ValueError(f"{path}: wrong header")
        for raw in reader:
            try:
                if None in raw or None in raw.values():
                    raise ValueError("wrong column count")
                row = {m: v if m in ("mode", "time") else Decimal(v) if m in ("confirm", "correct")
                       else parse(m, v) for m, v in raw.items()}
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
            yield reader.line_num, row


def read(path):
    rows, scales = {}, {}
    for line, row in cells(path, HEADER):
        key = tuple(row[m] for m in HEADER[:4])
        try:
            if key in rows:
                raise ValueError(f"duplicate {key}")
            audit(row)
            if scales.setdefault(key[:2], row["scale"]) != row["scale"]:
                raise ValueError("scale changed")
            rows[key] = row
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: {exc}") from exc
    expected = {(seed, mode, *case) for seed, mode, case in product(SEEDS, MODES, CONDITIONS)}
    if expected != rows.keys():
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    return rows


def read_probe(path):
    rows = {}
    for line, row in cells(path, PROBE):
        key = (row["seed"], row["kind"])
        if key in rows:
            raise ValueError(f"{path}:{line}: duplicate {key}")
        n = row["pairs"] - row["missing"]
        if not (0 <= n <= row["pairs"] and 0 <= row["rank2"] <= 2 * n
                and all(row[m].is_finite() and n / 2 <= row[m] <= n for m in ("confirm", "correct"))):
            raise ValueError(f"{path}:{line}: invalid paired probe counts or sums")
        rows[key] = row
    if rows.keys() != set(product(SEEDS, KINDS)):
        raise ValueError("unmatched probe cells")
    base = rows[SEEDS[0], "Immediate"]["pairs"]
    if not 1 <= base <= 60 or any(r["pairs"] != (base if r["kind"] == "Immediate" else 2 * base)
                                   for r in rows.values()):
        raise ValueError("inconsistent probe design")
    return rows


def probe_report(rows):
    tab("kind", "pairs", "missing", "valid", "q_confirm", "q_correct", "q_delta",
        "mirror_confirm", "mirror_correct", "mirror_delta", "rank_pct", "mirror_rank_pct",
        "positive_graphs", "valid_graphs")
    for kind in KINDS:
        group = [rows[s, kind] for s in SEEDS]
        pairs, missing, confirm, correct, rank2 = (sum(r[m] for r in group) for m in PROBE[2:])
        n = pairs - missing
        stats = ["n/a"] * 8
        if n:
            mirror = Decimal("1.5") * n
            sums = (confirm, correct, correct - confirm, mirror - confirm, mirror - correct, confirm - correct)
            stats = [*(f"{x/n:.9f}" for x in sums), f"{50*rank2/n:.3f}", f"{50*(2*n-rank2)/n:.3f}"]
        tab(kind, pairs, missing, n, *stats, sum(r["correct"] > r["confirm"] for r in group),
            sum(r["pairs"] > r["missing"] for r in group))


def passes(test, ref):
    n = ref["trials"]
    return (100 * (test["all"] - ref["all"]) >= 2 * n
            and all(100 * (test[m] - ref[m]) >= -n for m in PARTS)
            and controlled(test, ref))


def totals(rows, mode, case):
    return {m: sum(rows[s, mode, *case][m] for s in SEEDS) for m in ("trials", "ticks", "write", *FIELDS)}


def report(rows):
    tab("mode", "kind", "time", "trials", "ticks", *(m + "_pct" for m in FIELDS),
        "write", "write_delta_pct_vs_fast", "write_ok_graphs")
    for mode, case in product(MODES, CONDITIONS):
        c = totals(rows, mode, case)
        ok = sum(controlled(rows[s, mode, *case], rows[s, "Fast", *case]) for s in SEEDS)
        tab(mode, *case, c["trials"], c["ticks"], *(f'{100*c[m]/c["trials"]:.3f}' for m in FIELDS),
            c["write"], write_delta(c, totals(rows, "Fast", case)), ok)

    # Intersect seed identities, never the counts of successful graphs.
    tab("comparison", "kind", "time", "graphs", "decision", "passing_seeds")
    winners = {}
    for case in CONDITIONS:
        for control in CONTROLS:
            winners[control, case] = {s for s in SEEDS if passes(rows[s, "Predict", *case],
                                                                  rows[s, control, *case])}
        winners["joint", case] = set.intersection(*(winners[c, case] for c in CONTROLS))
    for control in (*CONTROLS, "joint"):
        winners[control, ("all", "all")] = set.intersection(*(winners[control, k] for k in CONDITIONS))
    for (control, case), seeds in winners.items():
        tab("Predict/" + control, *case, f"{len(seeds)}/10", "pass" if len(seeds) >= 8 else "fail",
            ",".join(map(str, sorted(seeds))) or "-")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--probe", type=Path, help="paired factors on unchanged Fast trajectories")
    args = parser.parse_args()
    rows = read(args.data)
    probe = read_probe(args.probe) if args.probe else None
    report(rows)
    if probe:
        probe_report(probe)


if __name__ == "__main__":
    main()
