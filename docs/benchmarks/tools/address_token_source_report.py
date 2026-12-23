"""Audit matched intervention and control rows from the write-key source study."""

import argparse
from itertools import product
from pathlib import Path
import sys

from address_write_rule_report import load, write_report


SPLITS = {
    "test": "test",
    "test-reversed": "test-reversed",
    "test-held-out-orders": "test-held-out",
}


def paired_rows(rows):
    results = []
    for label in ("value", "address"):
        expected = {(seed, arm, f"{prefix}-{label}-token", "64"): (seed, arm, split, "64")
                    for seed, arm, (split, prefix) in product(
                        ("11", "37", "91"), ("identity", "shared", "separate"), SPLITS.items())}
        observed = {key for key in rows if key[3] == "64" and key[2].endswith(f"-{label}-token")}
        if observed != expected.keys():
            raise ValueError(f"{label}: missing or unexpected intervention conditions")
        results.append({common: rows[key] for key, common in expected.items()})
    return results


def long_recall_rows(rows, source):
    expected = {(seed, arm, f"test-held-out-{source}-token", delay):
                (seed, arm, "test-held-out-orders", delay)
                for seed, arm, delay in product(
                    ("11", "37", "91"), ("identity", "shared", "separate"), ("256", "1024"))}
    observed = {key for key in rows if key[3] in ("256", "1024")}
    if observed != expected.keys():
        raise ValueError(f"{source}: missing or unexpected long-recall conditions")
    return {common: rows[key] for key, common in expected.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--trained-address-source", type=Path,
                        help="compare models trained and scored with matched key sources")
    parser.add_argument("--long-recall", action="store_true",
                        help="include the matched held-out rows at delays 256 and 1024")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--filler-control", type=Path,
                          help="compare two address-trained runs at delays 256 and 1024")
    controls.add_argument("--gate-control", type=Path,
                          help="compare the original fixed gate with this learned-gate run")
    controls.add_argument("--curriculum-control", type=Path,
                          help="compare repeated-filler training with a mixed-filler curriculum")
    controls.add_argument("--shuffle-training-control", type=Path,
                          help="compare cyclic and shuffled training on the same shuffled test")
    controls.add_argument("--retention-control", type=Path,
                          help="compare the trained retention with unit retention at inference")
    args = parser.parse_args()
    if args.long_recall and not args.trained_address_source:
        parser.error("--long-recall requires --trained-address-source")
    original = load(args.scores)
    if control_path := (args.filler_control or args.gate_control or args.curriculum_control
                        or args.shuffle_training_control or args.retention_control):
        if args.long_recall or args.trained_address_source:
            parser.error("this control already selects the long address-trained comparison")
        control = long_recall_rows(original, "address")
        candidate = long_recall_rows(load(control_path), "address")
        if args.retention_control:
            labels = ("trained_retention", "unit_retention")
        elif args.shuffle_training_control:
            labels = ("trained_cyclic_fillers", "trained_shuffled_fillers")
        elif args.curriculum_control:
            labels = ("trained_repeated_fillers", "trained_mixed_fillers")
        elif args.gate_control:
            labels = ("fixed_gate", "learned_gate")
        else:
            labels = ("repeated_filler", "filler_control")
        write_report(sys.stdout, control, candidate, labels)
        return
    control, intervention = paired_rows(original)
    if args.trained_address_source:
        changed = load(args.trained_address_source)
        _, trained = paired_rows(changed)
        if args.long_recall:
            control.update(long_recall_rows(original, "value"))
            trained.update(long_recall_rows(changed, "address"))
        write_report(sys.stdout, control, trained, ("trained_value_token", "trained_address_token"))
    else:
        write_report(sys.stdout, control, intervention, ("value_token", "address_token"))


if __name__ == "__main__":
    main()
