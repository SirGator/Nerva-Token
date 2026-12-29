"""Independent starts and different held pairs for grouping and afferents."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dialog_roles as r
import dialog_role_order as order

PERMUTATION = "AFDCEB"
KIND = "balanced-" + PERMUTATION
STARTS = range(16470, 16480)
PAIRS = ("AB", "BD", "DF", "FE", "EC", "CA")
TRAIN = tuple(pair.translate(str.maketrans(r.LETTERS, PERMUTATION)) for pair in r.BALANCED)
CONFIGS = [(o, "original") for o in order.ORDERS] + [("square", p) for p in ("even", "aligned", "sham")]


def one(root, binary, config, seed):
    grouping, projection = config
    dest = root / grouping / projection
    dest.mkdir(parents=True, exist_ok=True)
    return r.execute(dest, binary, seed, KIND, "full", order.LONG, (grouping, "2040", projection))


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, config, seed) for config in CONFIGS for seed in STARTS]
        return dict(version=1, runs=[f.result() for f in futures])


def validate(data):
    assert set(r.orientations(PAIRS)).isdisjoint(r.orientations(r.HELD))
    assert set(r.orientations(PAIRS)).isdisjoint(r.orientations(TRAIN))
    assert len(set(r.orientations(PAIRS + TRAIN))) == 30
    prefixes = {}
    for ((group, mode), seed), run in zip(r.product(CONFIGS, STARTS), data["runs"], strict=True):
        assert run["command"] == ["roles", str(seed), KIND, "full", group, "2040", mode]
        assert run["seed"] == seed and (run["kind"], run["mode"]) == (KIND, "full")
        r.controls(run, order.LONG)
        first = order.prefix(run, 120)
        assert prefixes.setdefault((mode, seed), first) == first
        for step, record in zip(range(30, 2041, 30), run["curve"], strict=True):
            assert record["update"] == step
            assert record["targets"] == 12*step and record["transitions"] == 24*step + 12*max(0, step-120)
            assert record["cells"] == 48 and record["edges"] == 400
            assert record["phase"] == ("Development" if step <= 120 else "Consolidation" if step <= 240 else "FineTuning")


def compare(before, after):
    delta = [y - x for x, y in zip(before, after, strict=True)]
    count = sum(x > 0 for x in delta)
    return count, sum(delta), count >= 8 and sum(delta) >= 12


def describe(data):
    results = {}
    for key in CONFIGS:
        g, m = key
        runs = [run for run in data["runs"] if run["command"][-3:] == [g, "2040", m]]
        tables = [r.index(run, order.LONG) for run in runs]
        print(*key, end=" ")
        order.report(runs, order.LONG, PAIRS, TRAIN)
        num = [r.evaluate(t[2040, "intact"], PAIRS)["complete"] for t in tables]
        print("at least four", sum(n >= 4 for n in num), "uncued after 120",
              sum(r.winner(t[120, "intact"][q]) == q[0] for t in tables for q in r.orientations(PAIRS)))
        results[key] = num
    for a, b in [(CONFIGS[0], CONFIGS[2]), (CONFIGS[5], CONFIGS[4])]:
        print(a, "to", b, compare(results[a], results[b]))
    order.costs(data["runs"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            ap.error("specify --binary and a fresh destination")
        result = train(args.train, args.binary, args.jobs)
        validate(result)
        r.write(args.archive, result)
    result = r.read(args.archive)
    validate(result)
    describe(result)
