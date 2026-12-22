"""Run and audit the three Token recall experiments on unseen write orders."""

import argparse
from itertools import product
from pathlib import Path
import subprocess

from address_write_rule_report import load, write_report


MODES = {
    "delta": "--learned-addresses",
    "normalized": "--learned-addresses-normalized",
    "mixed_order": "--learned-addresses-normalized-mixed-order",
}
SPLITS = (("validation", "0"), ("validation", "16"), ("test", "0"),
          ("test", "16"), ("test", "64"), ("test-reversed", "64"),
          ("test-held-out-orders", "64"))


def audit(rows):
    expected = {(seed, arm, split, delay)
                for seed, arm, (split, delay) in product(
                    ("11", "37", "91"), ("identity", "shared", "separate"), SPLITS,
                )}
    if rows.keys() != expected:
        raise ValueError(f"unexpected address study conditions: {expected ^ rows.keys()}")
    for key, row in rows.items():
        targets = {"test-held-out-orders": "960", "validation": "192"}.get(key[2], "240")
        if (row["updates"], row["train_targets"], row["targets"]) != ("864", "20736", targets):
            raise ValueError(f"{key}: unexpected training or evaluation budget")
    return rows


def run(binary, output):
    output.mkdir()
    results = {}
    for label, mode in MODES.items():
        path = output / f"{label}.csv"
        with path.open("w") as stream:
            subprocess.run([binary.resolve(), mode, "--held-out-orders"], stdout=stream, check=True)
        results[label] = audit(load(path))
    for baseline, candidate in (("delta", "normalized"), ("normalized", "mixed_order")):
        with (output / f"{baseline}-vs-{candidate}.tsv").open("w") as stream:
            write_report(stream, results[baseline], results[candidate], (baseline, candidate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.binary, args.output)


if __name__ == "__main__":
    main()
