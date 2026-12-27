"""Audit per-token Fast adjoints and summarize single verb losses in H95."""
import argparse
import csv
import math
from itertools import product
from pathlib import Path
from statistics import median

SEEDS = range(13401, 13404)
GAPS = (2, 8, 26, 98)
UPDATES = (0, 128)
ARMS = ("Fast", "NoWrite", "FastMixed", "NoWriteMixed")
STORIES = range(56, 64)
HEADER = "seed update arm story gap lag verb_nll dh ds cue_embedding".split()


def read(path):
    profiles = {k: {} for k in product(SEEDS, UPDATES, ARMS, STORIES, GAPS)
                if k[-1] == 98 or not k[2].endswith("Mixed")}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        if next(rows, None) != HEADER:
            raise ValueError(f"{path}: wrong header")
        for seed, update, arm, story, gap, lag, *values in rows:
            key = int(seed), int(update), arm, int(story), int(gap)
            i = int(lag)
            if key not in profiles or not 0 <= i <= key[-1] or i in profiles[key]:
                raise ValueError(f"unknown or duplicate row {key}, {i}")
            row = tuple(map(float, values))
            if len(row) != 4 or any(not math.isfinite(x) or x < 0 for x in row):
                raise ValueError(f"invalid norms or loss {key}, {i}")
            profiles[key][i] = row
    for key, p in profiles.items():
        if len(p) != key[-1] + 1 or p[0][1] == 0 or p[0][2] != 0:
            raise ValueError(f"incomplete profile or bad final gradient {key}")
        if len({(nll, embed) for nll, _, _, embed in p.values()}) != 1:
            raise ValueError(f"inconsistent verb loss or cue embedding gradient {key}")
    return profiles


def verify_training(directory):
    data = Path(__file__).resolve().parents[1] / "h94-training.tsv"
    with data.open(encoding="utf-8") as stream:
        ref = [(int(r["seed"]), int(r["update"]), r["nll"])
               for r in csv.DictReader(stream, delimiter="\t")
               if r["mode"] == "fast" and r["neurons"] == "1000" and r["phase"] == "train"]
    actual = []
    for seed in SEEDS:
        with (directory / f"{seed}.log").open(encoding="utf-8") as stream:
            actual.extend((int(s), int(i), nll) for s, i, nll in csv.reader(stream, delimiter="\t"))
    if len(actual) != 384 or actual != sorted(ref):
        raise ValueError("update losses differ from H94")


def report(profiles, by_seed):
    print("seed\tupdate\tarm\tgap\tverb_nll\tdh_final\tdh_ratio\tds_ratio\tembed_ratio\tzero_embed\tover_one\tmaximum")
    for seed in (*SEEDS, "all") if by_seed else ("all",):
        seeds = SEEDS if seed == "all" else [seed]
        for update, arm, gap in product(UPDATES, ARMS, GAPS):
            if arm.endswith("Mixed") and gap != 98:
                continue
            rows = []
            for s, story in product(seeds, STORIES):
                p = profiles[s, update, arm, story, gap]
                loss, h, trace, embed = p[gap]
                last = p[0][1]
                rows.append((loss, last, h / last, trace / last, embed / last))
            print(seed, update, arm, gap, *(f"{median(col):.5g}" for col in zip(*rows)),
                  sum(row[-1] == 0 for row in rows), sum(row[-1] > 1 for row in rows),
                  f"{max(row[-1] for row in rows):.5g}", sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--by-seed", action="store_true")
    parser.add_argument("--verify-training", type=Path, help="directory with per-seed training logs")
    args = parser.parse_args()
    if args.verify_training:
        verify_training(args.verify_training)
    report(read(args.data), args.by_seed)
