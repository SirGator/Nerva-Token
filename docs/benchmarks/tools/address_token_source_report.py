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
        observed = {key for key in rows if key[2].endswith(f"-{label}-token")}
        if observed != expected.keys():
            raise ValueError(f"{label}: missing or unexpected intervention conditions")
        results.append({common: rows[key] for key, common in expected.items()})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    control, intervention = paired_rows(load(args.scores))
    write_report(sys.stdout, control, intervention, ("value_token", "address_token"))


if __name__ == "__main__":
    main()
