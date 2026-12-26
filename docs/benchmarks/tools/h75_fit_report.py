"""Check the H75 training log and compare fixed pre/post settings per book."""

import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

START = (-5., 8., -12., 0., 0.)
FIELDS = "bias activity magnitude agreement u".split()


def read(path):
    rows = {}
    with path.open(newline="") as stream:
        table = csv.DictReader(stream, delimiter="\t")
        if table.fieldnames != "seed arm book passage phase scale bias activity magnitude agreement u targets nll write".split():
            raise ValueError("unexpected training schema")
        for r in table:
            key = (int(r["seed"]), r["arm"], int(r["book"]), int(r["passage"]), r["phase"])
            if key in rows or r["targets"] != "128" or None in r:
                raise ValueError(f"inconsistent training row {key}")
            params = tuple(float(r[k]) for k in FIELDS)
            scale, nll, write = (float(r[k]) for k in ("scale", "nll", "write"))
            if not all(map(isfinite, (*params, scale, nll, write))) or not (0 < scale <= 1 and nll >= 0 and write > 0):
                raise ValueError(f"invalid measurement {key}")
            rows[key] = (params, scale, nll, write)
    expected = {(s, a, 514, 0, f"train{i}") for s, a, i in product((37, 91), "BC", range(21))}
    expected.update(product((37, 91), "BC", (55, 16), range(4), ("initial", "trained")))
    if set(rows) != expected:
        raise ValueError("incomplete or unexpected experiment")
    return rows


def summary(rows):
    for seed, arm in product((37, 91), "BC"):
        trials = [rows[seed, arm, 514, 0, f"train{i}"] for i in range(21)]
        best, scale, loss, _ = trials[0]
        if best != START or (arm == "B" and scale != 1):
            raise ValueError("wrong initial configuration")
        i = 1
        for factor in (1, .5):
            for axis, step in enumerate((.5, 2, 2, 2, .05)):
                origin = best
                for direction in (-1, 1):
                    params, gain, nll, _ = trials[i]
                    proposed = list(origin)
                    proposed[axis] += direction * step * factor
                    if gain != scale or any(abs(x - y) > 1e-6 for x, y in zip(params, proposed)):
                        raise ValueError(f"unexpected candidate {seed}/{arm}/{i}")
                    if nll < loss:
                        best, loss = params, nll
                    i += 1
        for book in (55, 16):
            by_phase = []
            for phase, selected in (("initial", START), ("trained", best)):
                runs = [rows[seed, arm, book, p, phase] for p in range(4)]
                if any(params != selected or gain != scale for params, gain, _, _ in runs):
                    raise ValueError("test parameters differ from training selection")
                by_phase.append((mean(r[2] for r in runs), sum(r[3] for r in runs)))
            (before, w0), (after, w1) = by_phase
            change = 100 * (w1 / w0 - 1)
            yield (seed, arm, book, trials[0][2], loss, before, after, after - before,
                   change, int(after - before <= -.01 and abs(change) <= 10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    values = list(summary(read(parser.parse_args().fit)))
    print("seed\tarm\tbook\ttrain_initial\ttrain_final\tinitial\ttrained\tdelta\twrite_delta_pct\tpass")
    for row in values:
        print(*row, sep="\t")
