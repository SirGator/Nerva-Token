"""Audit H70-L trace accumulation and compare R16 with R1 on each graph."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import product
from math import isclose, isfinite
from pathlib import Path
import sys

SEEDS = range(6101, 6111)
SETS = {"R1": range(6201, 6213), "R4": range(6301, 6313), "R16": range(6401, 6413)}
RULES = ("Off", "Half", "Agreement", "Depression")
DELAYS = (16, 64)
EDGES = 60 * 2048
COUNTS = ("edges", "clip_events", "saturated")
SUMS = ("sum_raw", "sum_effective", "sum_net", "sum_drift_sq", "sum_initial_sq", "sum_depression")
FIELDS = (*COUNTS, *SUMS)
HEADER = ("seed", "filler_seed", "rule", "delay", *FIELDS)


def audit_cell(key, row):
    _, _, rule, delay = key
    events = EDGES * delay
    for field, limit in zip(COUNTS, (EDGES, events, EDGES)):
        if not 0 <= row[field] <= limit or (field == "edges" and row[field] != EDGES):
            raise ValueError(f"{key}: invalid {field}")
    raw, effective = row["sum_raw"], row["sum_effective"]
    # Allow for f32 operations, including the trace limit 0.9 and accumulation
    # of at most 64 signed changes. Compare the decision thresholds exactly.
    caps = (events * Decimal("0.225"), raw, effective, EDGES * Decimal("3.24"),
            EDGES * Decimal("0.81"), EDGES * 15 // 16 if rule == "Depression" else 0)
    for field, limit in zip(SUMS, caps):
        x = row[field]
        if not isfinite(x) or x < 0 or (x > limit and not isclose(x, limit, rel_tol=1e-5)):
            raise ValueError(f"{key}: invalid {field}")
    divisor = {"Off": 1, "Half": 2, "Agreement": 91, "Depression": 16}[rule]
    restored = effective * divisor
    if rule in ("Off", "Half") or restored < raw:
        if not isclose(restored, raw, rel_tol=1e-6):
            raise ValueError(f"{key}: inconsistent damping")


def read(paths):
    rows = {}
    missing = {key for fillers in SETS.values() for key in product(SEEDS, fillers, RULES, DELAYS)}
    for path in paths:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if tuple(reader.fieldnames or ()) != HEADER:
                raise ValueError(f"{path}: wrong header")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path}:{reader.line_num}: wrong column count")
                try:
                    for field in ("seed", "filler_seed", "delay", *COUNTS):
                        row[field] = int(row[field])
                    for field in SUMS:
                        row[field] = Decimal(row[field])
                except (InvalidOperation, ValueError) as error:
                    raise ValueError(f"{path}:{reader.line_num}: invalid {field}") from error
                key = (row["seed"], row["filler_seed"], row["rule"], row["delay"])
                if key not in missing:
                    raise ValueError(f"{path}: duplicate or unexpected cell {key}")
                audit_cell(key, row)
                missing.remove(key)
                rows[key] = row
    if missing:
        raise ValueError(f"missing {len(missing)} cells, including {min(missing)}")
    for (seed, f, rule, delay), row in rows.items():
        if row["sum_initial_sq"] != rows[seed, SETS["R1"][0], rule, 16]["sum_initial_sq"]:
            raise ValueError(f"{seed} {rule}: inconsistent sum_initial_sq")
        if delay == 16 and f in SETS["R4"]:
            other = rows[seed, f + 100, rule, 16]
            if any(row[m] != other[m] for m in FIELDS):
                raise ValueError(f"{seed} {f} {rule}: R4/R16 prefix mismatch")
        if delay == 64:
            short = rows[seed, f, rule, 16]
            if any(row[m] < short[m] for m in ("clip_events", "sum_raw", "sum_effective")):
                raise ValueError(f"{seed} {f} {rule}: decreasing cumulative measurement")
    return rows


def totals(rows, seeds, fillers, rule, delay):
    cells = [rows[s, f, rule, delay] for s, f in product(seeds, fillers)]
    return {m: sum(r[m] for r in cells) for m in FIELDS}


def decisions(rows, seed):
    base, repeat = (totals(rows, (seed,), SETS[name], "Off", 64) for name in ("R1", "R16"))
    a, b = base["sum_effective"], repeat["sum_effective"]
    # Coherence is a ratio of pooled sums. Use exact ratios at the 0.05 boundary.
    coherence = (a > 0 and b > 0 and
                 Fraction(repeat["sum_net"]) / Fraction(b) -
                 Fraction(base["sum_net"]) / Fraction(a) >= Fraction(1, 20))
    return dict(saturated=100 * (repeat["saturated"] - base["saturated"]) >= base["edges"],
                effective=a > 0 and 10 * b >= 11 * a,
                coherence=coherence,
                drift=100 * repeat["sum_drift_sq"] >= 144 * base["sum_drift_sq"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    rows = read(args.paths)
    if args.combine:
        writer = csv.DictWriter(sys.stdout, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
        return
    print("set", "rule", "delay", *FIELDS, sep="\t")
    for (name, fillers), rule, delay in product(SETS.items(), RULES, DELAYS):
        pooled = totals(rows, SEEDS, fillers, rule, delay)
        print(name, rule, delay, *(pooled[m] for m in FIELDS), sep="\t")
    results = {s: decisions(rows, s) for s in SEEDS}
    for name in results[SEEDS[0]]:
        passing = [s for s in SEEDS if results[s][name]]
        print(name, f"{len(passing)}/{len(SEEDS)}", "pass" if len(passing) >= 8 else "fail",
              *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
