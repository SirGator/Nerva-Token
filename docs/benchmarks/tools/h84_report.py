"""Audit H84 memory trajectories and compare retrieval at tick 16."""

import argparse
import csv
from itertools import product
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path

SEEDS = range(12101, 12111)
KINDS = ("Mixed", "Periodic")
ARMS = "Hold Fast Off NoInhib NoInhibOff Isolated Key Other Marker".split()
TICKS = (4, 8, 16, 32, 64)
POINTS = (("Start", 0), *product(ARMS, TICKS))
HEADER = "seed kind arm tick trials old new both fit_old fit_new fit_both rms spread".split()
RATES = HEADER[5:11]


def audit(row):
    n = row["trials"]
    if n != 972 or any(not 0 <= row[m] <= n for m in RATES):
        raise ValueError("invalid trial or hit count")
    for prefix in ("", "fit_"):
        old, new, both = (row[prefix + m] for m in ("old", "new", "both"))
        if not old + new - n <= both <= min(old, new):
            raise ValueError(f"impossible {prefix}both count")
    rms, spread = row["rms"], row["spread"]
    if not 0 <= rms <= 1 or not isfinite(spread) or spread < 0:
        raise ValueError("invalid rms or spread")
    if spread > rms and not isclose(spread, rms, rel_tol=1e-9):
        raise ValueError("spread exceeds rms")


def read(path):
    rows = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("wrong column count")
                for field in ("seed", "tick", "trials", *RATES):
                    row[field] = int(row[field])
                for field in ("rms", "spread"):
                    row[field] = float(row[field])
                key = tuple(row[m] for m in HEADER[:4])
                if key in rows:
                    raise ValueError(f"duplicate {key}")
                audit(row)
                rows[key] = row
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    expected = {(seed, kind, *point) for seed, kind, point in product(SEEDS, KINDS, POINTS)}
    if rows.keys() != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    return rows


def passes(rows, seed, kind, arm):
    test = rows[seed, kind, arm, 16]
    start = rows[seed, kind, "Start", 0]
    controls = (start, rows[seed, kind, "Off", 16], rows[seed, kind, "Isolated", 16])
    n = test["trials"]
    return (3 * test["old"] >= 2 * n
            and all(100 * (test["old"] - ref["old"]) >= 5 * n for ref in controls)
            and 100 * (test["both"] - start["both"]) >= 5 * n
            and 100 * (test["new"] - start["new"]) >= -2 * n)


def tab(*args):
    print(*args, sep="\t")


def report(rows):
    tab("kind", "arm", "tick", "n", *(m + "_pct" for m in RATES), "rms", "spread")
    totals = {}
    for kind, (arm, tick) in product(KINDS, POINTS):
        cells = [rows[s, kind, arm, tick] for s in SEEDS]
        hits = {m: sum(r[m] for r in cells) for m in ("trials", *RATES)}
        totals[kind, arm, tick] = hits
        n = hits["trials"]
        scales = (sqrt(fsum(r[m] ** 2 for r in cells) / len(cells)) for m in ("rms", "spread"))
        tab(kind, arm, tick, n, *(f"{100*hits[m]/n:.3f}" for m in RATES), *(f"{x:.9g}" for x in scales))
    tab("arm", "kind", "graphs", "decision", "passing_seeds")
    for arm in ("Hold", "Fast"):
        winners = {k: {s for s in SEEDS if passes(rows, s, k, arm)} for k in KINDS}
        winners["joint"] = set.intersection(*winners.values())
        for kind, seeds in winners.items():
            tab(arm, kind, f"{len(seeds)}/{len(SEEDS)}", "pass" if len(seeds) >= 8 else "fail",
                ",".join(map(str, sorted(seeds))) or "-")
    tab("kind", "tick", "old_interaction_pp", "fit_old_interaction_pp")
    for kind in KINDS:
        h, o, i, io = (totals[kind, a, 16] for a in ("Hold", "Off", "NoInhib", "NoInhibOff"))
        gains = (h[m] - o[m] - i[m] + io[m] for m in ("old", "fit_old"))
        tab(kind, 16, *(f"{100*x/h['trials']:.3f}" for x in gains))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    report(read(parser.parse_args().data))


if __name__ == "__main__":
    main()
