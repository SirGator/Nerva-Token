"""Audit H83 input, writing and retrieval interventions on decoded values."""

import argparse
import csv
from itertools import product
from pathlib import Path

import h83_decode
from h83_report import KINDS, SEEDS, tab

INPUTS = ("Value", "Silent")
WRITES = ("Fast", "Hold")
OTHERS = ("Other1", "Other2", "Other3")
STAGES = ("T1", "T2", "T3", "T4", *(s + suffix for suffix in ("", "Off")
                                  for s in ("Key", "Wait", *OTHERS)))
HEADER = "seed kind input writes stage trials old new".split()


def read(path, decode=None):
    rows = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("wrong column count")
                for field in ("seed", "trials", "old", "new"):
                    row[field] = int(row[field])
                key = tuple(row[m] for m in HEADER[:5])
                if key in rows:
                    raise ValueError(f"duplicate {key}")
                if row["trials"] != 972 or any(not 0 <= row[m] <= 972 for m in ("old", "new")):
                    raise ValueError("invalid trial or value counts")
                if row["input"] == "Silent" and row["new"] != 324:
                    raise ValueError("inconsistent Silent control")
                rows[key] = row
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    expected = set(product(SEEDS, KINDS, INPUTS, WRITES, STAGES))
    if rows.keys() != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    prior = h83_decode.read(decode) if decode is not None else None
    for seed, kind in product(SEEDS, KINDS):
        for stimulus in INPUTS:
            fast, hold = (rows[seed, kind, stimulus, w, "T1"] for w in WRITES)
            if dict(fast, writes="Hold") != hold:
                raise ValueError(f"{seed} {kind} {stimulus}: T1 counts differ")
        if prior is not None:
            t4 = rows[seed, kind, "Value", "Fast", "T4"]
            if any(t4[m] != prior[seed, kind, "After"][m] for m in ("old", "new")):
                raise ValueError(f"{seed} {kind}: T4 differs from After")
    return rows


def report(rows):
    tab("kind", "input", "stage", "n_per_arm", "fast_old_pct", "fast_new_pct",
        "hold_old_pct", "hold_new_pct", "fast_better_old_graphs")
    old = {}
    n = 972 * len(SEEDS)
    for kind, stimulus, stage in product(KINDS, INPUTS, STAGES):
        rates = []
        for arm in WRITES:
            group = [rows[s, kind, stimulus, arm, stage] for s in SEEDS]
            hits = [sum(r[m] for r in group) for m in ("old", "new")]
            old[kind, stimulus, arm, stage] = hits[0]
            rates.extend(f"{100*x/n:.3f}" for x in hits)
        wins = sum(rows[s, kind, stimulus, "Fast", stage]["old"] > rows[s, kind, stimulus, "Hold", stage]["old"]
                   for s in SEEDS)
        tab(kind, stimulus, stage, n, *rates, wins)
    tab("kind", "input", "writes", "old_key_wait_pp", "old_keyoff_waitoff_pp",
        "old_interaction_pp", "old_key_t4_pp")
    for case in product(KINDS, INPUTS, WRITES):
        key, wait, off, wait_off, t4 = (old[case + (s,)] for s in ("Key", "Wait", "KeyOff", "WaitOff", "T4"))
        active, inactive = key - wait, off - wait_off
        tab(*case, *(f"{100*x/n:.3f}" for x in (active, inactive, active - inactive, key - t4)))
    tab("kind", "input", "writes", "reading", "key_pct", "other_mean_pct", "difference_pp",
        "key_better_than_all_three_graphs")
    for kind, stimulus, arm, suffix in product(KINDS, INPUTS, WRITES, ("", "Off")):
        key = old[kind, stimulus, arm, "Key" + suffix]
        others = sum(old[kind, stimulus, arm, s + suffix] for s in OTHERS)
        wins = sum(rows[i, kind, stimulus, arm, "Key" + suffix]["old"]
                   > max(rows[i, kind, stimulus, arm, s + suffix]["old"] for s in OTHERS) for i in SEEDS)
        tab(kind, stimulus, arm, suffix or "On", f"{100*key/n:.3f}", f"{100*others/(3*n):.3f}",
            f"{100*(3*key-others)/(3*n):.3f}", wins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--decode", type=Path, help="check the Value/Fast T4 baseline against H83 After")
    args = parser.parse_args()
    report(read(args.data, args.decode))


if __name__ == "__main__":
    main()
