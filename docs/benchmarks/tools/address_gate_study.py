"""Run and audit fixed versus learned write gates in the Token recall task."""

import argparse
import csv
from pathlib import Path
import subprocess

from address_token_source_report import long_recall_rows, paired_rows
from address_write_rule_report import load, write_report


GATE_COLUMNS = ("gate_first_value", "gate_first_filler", "gate_last_filler")


def gate_rows(fixed, learned, *, require_fixed=True):
    for (seed, arm, split, delay), row in sorted(fixed.items()):
        other = learned[seed, arm, split, delay]
        control = tuple(float(row[field]) for field in GATE_COLUMNS)
        candidate = tuple(float(other[field]) for field in GATE_COLUMNS)
        if any(not 0 <= value <= 1 for value in control):
            raise ValueError(f"{seed}/{arm}: invalid control gate opening")
        if require_fixed and any(abs(value - 0.9) > 1e-6 for value in control):
            raise ValueError(f"{seed}/{arm}: fixed gate changed from 0.9")
        if any(not 0 <= value <= 1 for value in candidate):
            raise ValueError(f"{seed}/{arm}: invalid learned gate opening")
        if delay == "256":
            yield (seed, arm, *control, *candidate)


def report(fixed, learned, output, labels=("fixed_gate", "learned_gate")):
    fixed_rows, learned_rows = load(fixed), load(learned)
    fixed_short, learned_short = (paired_rows(rows)[1] for rows in (fixed_rows, learned_rows))
    fixed_long, learned_long = (long_recall_rows(rows, "address") for rows in (fixed_rows, learned_rows))
    gates = list(gate_rows(fixed_long, learned_long, require_fixed=labels[0] == "fixed_gate"))
    for label, baseline, candidate in (
        ("short", fixed_short, learned_short),
        ("long", fixed_long, learned_long),
    ):
        with (output / f"{label}.tsv").open("w") as stream:
            write_report(stream, baseline, candidate, labels)
    with (output / "gates.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("seed", "arm", *(f"{mode}_{field}" for mode in labels
                                         for field in GATE_COLUMNS)))
        writer.writerows(gates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--varied", action="store_true", help="use alternating address-symbol distractors")
    parser.add_argument("--curriculum", action="store_true",
                        help="compare two learned gates trained with repeated versus mixed fillers")
    parser.add_argument("--extended", action="store_true",
                        help="increase the longer training delay to 64 in both arms")
    args = parser.parse_args()
    args.output.mkdir()
    delay = "--long-recall-varied" if args.varied else "--long-recall"
    if args.curriculum:
        modes = (("trained_repeated_fillers", "learned"), ("trained_mixed_fillers", "learned-mixed-fillers"))
    else:
        modes = (("fixed_gate", "fixed"), ("learned_gate", "learned"))
    labels = tuple(label for label, _ in modes)
    train = ["--extended-gate-training"] if args.extended else []
    for _, gate in modes:
        with (args.output / f"{gate}.csv").open("w") as stream:
            subprocess.run([args.binary.resolve(), "--learned-addresses-normalized",
                            f"--train-{gate}-write-gate", delay, *train], stdout=stream, check=True)
    fixed, learned = (args.output / f"{gate}.csv" for _, gate in modes)
    report(fixed, learned, args.output, labels)


if __name__ == "__main__":
    main()
