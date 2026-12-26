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
        def pct(field):
            return f"{100 * counts[field] / n:.2f}"

        tab(kind, mode, n, solved, counts["var_all"], pct("var_all"), counts["gained"],
            counts["lost"], f'{100 * (solved - counts["lost"]) / solved:.2f}' if solved else "n/a",
            pct("var_corrected"), pct("var_spared"), pct("both_spared"),
            f'{100 * (counts["var_write"] / counts["write"] - 1):.2f}' if counts["write"] else "n/a", ok)


HEADS = ("fit", "balanced")
TIMES = ("", "var_")
METRICS = (*FIELDS, "gained", "lost")


def check_transfer(key, ref, r, head):
    n = ref["trials"]
    for prefix in TIMES:
        old = ref[prefix + "all"]
        kept, corrected, spared, new, gained, lost = [r[f"{head}_{prefix}{m}"] for m in METRICS]
        if (not 0 <= gained <= n - old or not 0 <= lost <= old or old + gained != new + lost
                or not max(0, kept + corrected + spared - 2 * n) <= new <= min(kept, corrected, spared)
                or max(kept, corrected, spared) > n):
            raise ValueError(f"{key}: inconsistent transfer")
    # Both sets are subsets of the old head's failures under varied timing.
    lost, gained = ref["lost"], r[head + "_var_gained"]
    failures = n - ref["var_all"]
    if not max(0, lost + gained - failures) <= r[head + "_recovered"] <= min(lost, gained):
        raise ValueError(f"{key}: inconsistent recovery")


def readout_report(path, reference):
    extra = [f"{h}_{t}{m}" for h, t, m in product(HEADS, TIMES, METRICS)]
    extra.extend(h + "_recovered" for h in HEADS)
    fitted = {}
    with path.open(newline="") as stream:
        table = csv.DictReader(stream, delimiter="\t")
        if table.fieldnames != HEADER + extra:
            raise ValueError("unexpected readout schema")
        for raw in table:
            if None in raw or None in raw.values():
                raise ValueError("missing or extra readout field")
            key = int(raw["seed"]), raw["mode"], raw["kind"]
            if key not in reference:
                raise ValueError(f"{key}: unknown readout cell")
            ref = reference[key]
            if key in fitted or any(
                (raw[m] if m in ("mode", "kind") else parse(m.removeprefix("var_"), raw[m])) != ref[m]
                for m in HEADER
            ):
                raise ValueError(f"{key}: duplicate or changed original readout")
            r = {m: int(raw[m]) for m in extra}
            for head in HEADS:
                check_transfer(key, ref, r, head)
            fitted[key] = r
    if reference.keys() != fitted.keys():
        raise ValueError("missing readout cells")
    tab("head", "kind", "mode", "test", "all_before", "all_after", "after_pct",
        "kept_pct", "corrected_pct", "spared_pct", "gained", "lost")
    for head, kind, mode, prefix in product(HEADS, KINDS, MODES, TIMES):
        keys = [(s, mode, kind) for s in SEEDS]
        n = sum(reference[k]["trials"] for k in keys)
        old = sum(reference[k][prefix + "all"] for k in keys)
        sums = {m: sum(fitted[k][f"{head}_{prefix}{m}"] for k in keys) for m in METRICS}
        tab(head, kind, mode, "varied" if prefix else "regular", old, sums["all"],
            *(f"{100 * sums[m] / n:.2f}" for m in ("all", "kept", "corrected", "spared")),
            sums["gained"], sums["lost"])
    tab("head", "kind", "mode", "lost_on_timing_change", "recovered", "recovered_pct")
    for head, kind, mode in product(HEADS, KINDS, MODES):
        keys = [(s, mode, kind) for s in SEEDS]
        lost = sum(reference[k]["lost"] for k in keys)
        recovered = sum(fitted[k][head + "_recovered"] for k in keys)
        tab(head, kind, mode, lost, recovered, f"{100 * recovered / lost:.2f}" if lost else "n/a")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spacing", type=Path)
    parser.add_argument("--readout", type=Path)
    parser.add_argument("--main", type=Path, default=Path(__file__).resolve().parents[1] / "h82.tsv")
    args = parser.parse_args()
    rows = read(args.spacing, read_main(args.main))
    report(rows)
    if args.readout:
        readout_report(args.readout, rows)
