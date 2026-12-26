"""Verify the repeated regular controls and report paired timing perturbations."""

import argparse
import csv
from itertools import product
from pathlib import Path

from h82_report import BASE, SEEDS, controlled, parse, read as read_main, tab

MODES = ("End", "Half", "Local", "Late", "Fast")
KINDS = ("Mixed", "Periodic")
FIELDS = ("kept", "corrected", "spared", "all")
HEADER = ("seed mode kind trials ticks kept corrected spared all write "
          "var_kept var_corrected var_spared var_all var_write gained lost both_spared").split()


def read(path, main):
    rows = {}
    with path.open(newline="") as stream:
        table = csv.DictReader(stream, delimiter="\t")
        if table.fieldnames != HEADER:
            raise ValueError("unexpected spacing schema")
        for record in table:
            if None in record or None in record.values():
                raise ValueError("missing or extra field")
            r = {k: v if k == "mode" else parse(k.removeprefix("var_"), v)
                 for k, v in record.items()}
            key = seed, mode, kind = r["seed"], r["mode"], r["kind"]
            ref = main.get((seed, *BASE, mode, kind, 64))
            if key in rows or not ref or any(r[k] != ref[k] for k in ("trials", *FIELDS, "write")):
                raise ValueError(f"{key}: duplicate or changed regular control")
            n = r["trials"]
            parts = [r["var_" + m] for m in FIELDS[:-1]]
            if (r["ticks"] != 4 * ref["events"] or any(not 0 <= t <= n for t in parts)
                    or not max(0, sum(parts) - 2 * n) <= r["var_all"] <= min(parts)):
                raise ValueError(f"{key}: inconsistent time or performance")
            if (not 0 <= r["gained"] <= n - r["all"] or not 0 <= r["lost"] <= r["all"]
                    or r["all"] + r["gained"] != r["var_all"] + r["lost"]
                    or not max(r["all"] - r["lost"], r["spared"] + r["var_spared"] - n)
                    <= r["both_spared"] <= min(r["spared"], r["var_spared"])):
                raise ValueError(f"{key}: inconsistent paired outcomes")
            rows[key] = r
    if set(rows) != set(product(SEEDS, MODES, KINDS)):
        raise ValueError("incomplete timing comparisons")
    return rows


def report(rows):
    tab("kind", "mode", "trials", "all", "var_all", "var_pct", "gained", "lost",
        "retained_pct", "var_corrected_pct", "var_spared_pct", "both_spared_pct",
        "write_delta_pct", "write_ok_graphs")
    for kind, mode in product(KINDS, MODES):
        cells = [rows[s, mode, kind] for s in SEEDS]
        counts = {m: sum(r[m] for r in cells) for m in HEADER[3:]}
        ok = sum(controlled({"write": r["var_write"]}, r) for r in cells)
        n = counts["trials"]
        solved = counts["all"]
        pct = lambda field: f"{100 * counts[field] / n:.2f}"
        tab(kind, mode, n, solved, counts["var_all"], pct("var_all"), counts["gained"],
            counts["lost"], f'{100 * (solved - counts["lost"]) / solved:.2f}' if solved else "n/a",
            pct("var_corrected"), pct("var_spared"), pct("both_spared"),
            f'{100 * (counts["var_write"] / counts["write"] - 1):.2f}' if counts["write"] else "n/a", ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spacing", type=Path)
    parser.add_argument("--main", type=Path, default=Path(__file__).resolve().parents[1] / "h82.tsv")
    args = parser.parse_args()
    report(read(args.spacing, read_main(args.main)))
