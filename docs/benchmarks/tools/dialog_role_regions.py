"""Rearrange just the receptor destinations before the first tick."""
import argparse
from fractions import Fraction
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dialog_roles as r
import dialog_role_order as order

MODES = ("original", "even", "aligned", "sham")


def one(root, binary, mode, seed):
    dest = root / mode
    dest.mkdir(parents=True, exist_ok=True)
    return r.execute(dest, binary, seed, "balanced", "full", order.LONG, ("square", "2040", mode))


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, mode, seed) for mode in MODES for seed in r.SEEDS]
        return dict(version=1, runs=[f.result() for f in futures])


def validate(data, original):
    base = {run["seed"]: run for run in original["runs"] if run["command"][-2:] == ["square", "2040"]}
    for (mode, seed), run in zip(r.product(MODES, r.SEEDS), data["runs"], strict=True):
        assert run["command"] == ["roles", str(seed), "balanced", "full", "square", "2040", mode]
        assert run["seed"] == seed
        r.controls(run, order.LONG)
        if mode == "original":
            assert run["scores"] == base[seed]["scores"]
            assert order.prefix(run, 2040) == order.prefix(base[seed], 2040)
        ref = base[seed]["curve"]
        for a, b in zip(run["curve"], ref, strict=True):
            for k in a.keys() - {"seconds", "loss"}:
                assert a[k] == b[k]


CYCLE = ("AF", "FC", "CB", "BE", "ED", "DA")


def shift_interval(scores, pair):
    # The Rust archive uses the shortest round-trip spelling of f32 logits.
    # Preserve exact dyadic values at strict comparisons, including ties.
    precise = {q: [Fraction(struct.unpack("<f", struct.pack("<f", x))[0]) for x in scores[q]]
               for p in (pair, pair[::-1]) for q in (p+"1", p+"2")}
    x, y, u, v = r.signed_gaps(precise, pair)
    # signed_gaps has already reversed the signs at the two off-diagonals.
    return -min(x, v), min(y, u)


def diagnostic(scores):
    intervals = [shift_interval(scores, p) for p in CYCLE]
    feasible = sum(lo < hi for lo, hi in intervals)
    lower, upper = [sum(x) for x in zip(*intervals)]
    return feasible, lower < 0 < upper, float(lower), float(upper)


def describe(data):
    for mode in MODES:
        runs = [run for run in data["runs"] if run["command"][-1] == mode]
        print(mode, end=" ")
        order.report(runs, order.LONG)
        print("intervals", [diagnostic(r.index(run, order.LONG)[2040, "intact"]) for run in runs])
        print("first at 120", sum(r.winner(r.index(run, order.LONG)[120, "intact"][q]) == q[0]
                                   for run in runs for q in r.orientations(r.HELD)))
    order.costs(data["runs"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--original", type=Path, default=Path(__file__).resolve().parents[1] / "dialog-roles/order.json.gz")
    args = ap.parse_args()
    base = r.read(args.original)
    if args.train:
        if not args.binary or args.archive.exists():
            ap.error("specify --binary and a fresh destination")
        result = train(args.train, args.binary, args.jobs)
        validate(result, base)
        r.write(args.archive, result)
    result = r.read(args.archive)
    validate(result, base)
    describe(result)
