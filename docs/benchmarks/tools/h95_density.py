"""Audit the H95 color game and count paired counterfactual predictions."""

import argparse
import csv
from itertools import product
from math import fsum, isfinite
from pathlib import Path

HEADER = "neurons seed arm phase nll scene bits slot target prediction margin".split()
SEEDS = {128: range(13501, 13506), 1000: range(13501, 13504)}
ARMS = ("Sparse", "Dense")
PHASES = ("start", "validation", "test", "no_write")
COLORS = ("Rot", "Blau")
VOCAB = "<s> </s> Rot Blau zieht , und . Nun ruft Mia Jan Leo Ben Anna Emil Ada Paul".split()


def read(path):
    rows, losses = {}, {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader, None) != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            try:
                width, seed, arm, phase, loss, scene, bits, slot, target, prediction, margin = row
                width, seed, scene, bits, slot = map(int, (width, seed, scene, bits, slot))
                loss, margin = float(loss), float(margin)
                key = (width, seed, arm, phase, scene, bits, slot)
                if seed not in SEEDS.get(width, ()) or arm not in ARMS or phase not in PHASES or (
                        scene not in range(8) or bits not in range(8) or slot not in range(3)):
                    raise ValueError(f"unknown condition {key}")
                if key in rows:
                    raise ValueError(f"duplicate {key}")
                if not isfinite(loss) or loss < 0 or losses.setdefault(key[:4], loss) != loss:
                    raise ValueError("invalid or inconsistent loss")
                if target != COLORS[(bits >> slot) & 1] or prediction not in VOCAB or not isfinite(margin):
                    raise ValueError("invalid target, prediction or margin")
                if prediction in COLORS and ((prediction == target and margin < 0)
                                             or (prediction != target and margin > 0)):
                    raise ValueError("margin contradicts color prediction")
                rows[key] = (prediction, margin)
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    for width, seeds in SEEDS.items():
        for tail in product(seeds, ARMS, PHASES, range(8), range(8), range(3)):
            key = (width, *tail)
            if key not in rows:
                raise ValueError(f"missing {key}")
            if key[3] == "start" and key[2] == "Dense":
                ref = (width, key[1], "Sparse", *key[3:])
                if rows[key] != rows[ref] or losses[key[:4]] != losses[ref[:4]]:
                    raise ValueError(f"different initial states {key}")
    return rows, losses


def paired(rows, prefix, slot):
    hits = both = changed = 0
    margins = []
    mask = 1 << slot
    for scene, bits in product(range(8), range(8)):
        if bits & mask:
            continue
        red, a = rows[(*prefix, scene, bits, slot)]
        blue, b = rows[(*prefix, scene, bits | mask, slot)]
        hits += (red == "Rot") + (blue == "Blau")
        both += red == "Rot" and blue == "Blau"
        changed += red != blue
        margins.append((a+b)/2)
    return hits, both, changed, fsum(margins)/len(margins)


def report(rows, losses):
    print("neurons\tarm\tphase\tnll\tcall\thits\tn\tboth\tpairs\tchanged\tmargin")
    for width, seeds in SEEDS.items():
        for arm, phase, slot in product(ARMS, PHASES, range(3)):
            prefixes = [(width, s, arm, phase) for s in seeds]
            nll = fsum(losses[k] for k in prefixes) / len(seeds)
            hits, both, changed, margins = zip(*(paired(rows, p, slot) for p in prefixes))
            print(width, arm, phase, f"{nll:.6f}", slot+1, sum(hits), 64*len(seeds), sum(both),
                  32*len(seeds), sum(changed), f"{fsum(margins)/len(seeds):.8g}", sep="\t")
    print("neurons\tseed\tlast_sparse_pct\tlast_dense_pct\tdifference_pp")
    for width, seeds in SEEDS.items():
        gains = []
        for seed in seeds:
            a, b = [paired(rows, (width, seed, arm, "test"), 2)[1] for arm in ARMS]
            gains.append(b-a)
            print(width, seed, *(f"{100*k/32:.3f}" for k in (a, b, b-a)), sep="\t")
        print(width, "mean", "-", "-", f"{100*sum(gains)/(32*len(seeds)):.3f}", sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    report(*read(parser.parse_args().data))
