"""Audit H94 completions and score varying fields, one-field flips and exact sequences."""
import argparse
import csv
from collections import Counter
from itertools import product
from pathlib import Path

SEEDS = range(13201, 13211)
GAPS = (16, 64, 128)
HELD = ("1111", "1122", "2211", "2222")
ANSWERS = (("quakt", "bellt", "kräht"), ("ist", "schneit", "donnert"),
           ("lacht", "flackert", "knarrt"), ("rauscht", "knackt", "rollt"))
FIELDS = tuple("".join(v) for v in product("012", repeat=4) if v != tuple("0000"))
HEADER = "seed fit load gap story fields generated".split()


def read(path, rotated=False):
    expected = {(seed, fit, gap, story, ids)
                for fit, fields in [("Full", FIELDS), ("Transfer", HELD)]
                for seed, gap, story, ids in product(SEEDS, GAPS, range(6), fields)}
    outputs = {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if next(rows, None) != HEADER:
            raise ValueError(f"{path}: wrong header")
        for seed, fit, load, gap, story, fields, generated in rows:
            if fit.endswith("Rotated") != rotated:
                raise ValueError(f"unexpected rotation in {path}")
            key = (int(seed), fit.removesuffix("Rotated"), int(gap), int(story), fields)
            tokens = generated.split()
            if key not in expected or int(load) != 4 - fields.count("0"):
                raise ValueError(f"unknown or duplicate H94 case {key}")
            if len(tokens) != 7 or " ".join(tokens) != generated:
                raise ValueError(f"invalid continuation {key}")
            expected.remove(key)
            outputs[key] = tokens
    if expected:
        raise ValueError(f"missing {len(expected)} cases")
    return outputs


def score(outputs, seeds, fit, load, gap, rotated=False):
    # FullMatched uses exactly the cases evaluated by Transfer.
    fields = [f for f in FIELDS if 4 - f.count("0") == load] if fit == "Full" else HELD
    arm = "Transfer" if fit == "Transfer" else "Full"
    counts = Counter()
    for seed, story, ids in product(seeds, range(6), fields):
        tokens = outputs[seed, arm, gap, story, ids]
        target = [a[int(v)] for a, v in zip(ANSWERS, ids)]
        # Score in input field order, independently of the answer position.
        if rotated:
            target = target[2:] + target[:2]
        counts["cases"] += 1
        counts["exact"] += tokens == " . ".join(target).split()
        for i, v in enumerate(ids):
            if v == "0":
                continue
            pos = (i + 2) % 4 if rotated else i
            correct = tokens[2 * pos] == target[pos]
            counts["active"] += 1
            counts["hits"] += correct
            counts["errors_first"] += pos == 0 and not correct
            counts["errors_animal"] += i == 0 and not correct
            counts["errors_default"] += tokens[2 * pos] == ANSWERS[i][0]
            if fit == "Full" and v == "1":
                twin = ids[:i] + "2" + ids[i + 1:]
                other = outputs[seed, arm, gap, story, twin]
                counts["pairs"] += 1
                counts["both"] += correct and other[2 * pos] == ANSWERS[i][2]
    return counts


def report(outputs, by_seed, rotated=False):
    print("seed\tfit\tload\tgap\tcases\thits\tactive\tactive_pct\tpair_pct\texact\texact_pct\terrors_first\terrors_default\terrors_animal")
    for seed in (*SEEDS, "all") if by_seed else ("all",):
        seeds = SEEDS if seed == "all" else [seed]
        for fit in ("Full", "FullMatched", "Transfer"):
            for load, gap in product(range(1, 5) if fit == "Full" else [4], GAPS):
                c = score(outputs, seeds, fit, load, gap, rotated)
                print(seed, fit, load, gap, c["cases"], c["hits"], c["active"],
                      f"{100 * c['hits'] / c['active']:.3f}",
                      f"{100 * c['both'] / c['pairs']:.3f}" if c["pairs"] else "-",
                      c["exact"], f"{100 * c['exact'] / c['cases']:.3f}", c["errors_first"],
                      c["errors_default"], c["errors_animal"], sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--by-seed", action="store_true")
    parser.add_argument("--rotated", action="store_true")
    args = parser.parse_args()
    report(read(args.data, args.rotated), args.by_seed, args.rotated)
