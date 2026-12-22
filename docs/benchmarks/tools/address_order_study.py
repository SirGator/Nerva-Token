"""Run and audit the three Token recall experiments on unseen write orders."""

import argparse
import csv
from itertools import product
import math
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


GEOMETRY = ("mean_abs_key_cosine", "key_pairs", "mean_key_cosine_distance", "matched_keys", "zero_keys")


def geometry_rows(results):
    for mode, rows in results.items():
        for key, row in sorted(rows.items()):
            if key[3] != "64":
                continue
            overlap, pairs, distance, matched, zero = (row[column] for column in GEOMETRY)
            keys = int(row["targets"])
            pairs, matched, zero = int(pairs), int(matched), int(zero)
            if not (0 <= zero <= keys and 0 <= matched <= keys - zero
                    and 0 <= pairs <= 3 * keys // 2):
                raise ValueError(f"{mode}/{key}: invalid key geometry counts")
            if zero == 0 and pairs != 3 * keys // 2:
                raise ValueError(f"{mode}/{key}: missing key pairs")
            for value, count, upper in ((overlap, pairs, 1.0), (distance, matched, 2.0)):
                if count:
                    if not 0 <= float(value) <= upper or not math.isfinite(float(value)):
                        raise ValueError(f"{mode}/{key}: invalid cosine statistic")
                elif value:
                    raise ValueError(f"{mode}/{key}: cosine statistic without observations")
            yield (mode, *key, overlap, pairs, distance, matched, zero)


def write_geometry_report(stream, results):
    rows = list(geometry_rows(results))
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("mode", "seed", "arm", "split", "delay", *GEOMETRY))
    writer.writerows(rows)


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
    with (output / "geometry.tsv").open("w") as stream:
        write_geometry_report(stream, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.binary, args.output)


if __name__ == "__main__":
    main()
