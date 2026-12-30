"""Cross the experience schedule with graph/development seeds in the two German cohorts."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_word_rule_replay as u

x, r, t = u.x, u.r, u.t
ARMS = u.ARMS
PAIRS = tuple(zip(u.SEEDS, t.SEEDS, strict=True))
SWAP = {s: peer for a, b in PAIRS for s, peer in ((a, b), (b, a))}
SEEDS = tuple(SWAP)
EARLY = u.DATA / "rule-replay.json.gz"


def settings(seed, spec):
    # The entire timetable including turns stays with the experience.
    args = t.settings(seed, spec)
    if args[7] != str(seed) or "--ordered" not in args:
        raise ValueError("unexpected training command")
    args[7] = str(SWAP[seed])
    return args


def train(root, binary, jobs, resume=False):
    return x.train_cached(root, binary, jobs, ARMS, SEEDS, settings, t.a.batches, resume)


def check_match(a, b):
    if (
        any(a[k] != b[k] for k in ("seed", "arm", "train", "plan", "lexicon", "vocab", "counts"))
        or a["stream"]["inputs"] != b["stream"]["inputs"]
        or [e["questions"] for e in a["observations"]]
        != [e["questions"] for e in b["observations"]]
    ):
        raise ValueError("different experiences or tests")
    before, after = a["settings"], b["settings"]
    if (
        before[:7] + before[8:] != after[:7] + after[8:]
        or before[7] != str(a["seed"])
        or after[7] != str(SWAP[a["seed"]])
    ):
        raise ValueError("the graph seed must be the sole argument change")


def reference(data):
    first, later = r.read(EARLY), r.read(u.SECOND)
    if len({v["engine"] for v in (data, first, later)}) != 1:
        raise ValueError("execution changed")
    old = {
        (v["seed"], v["arm"]): v
        for trials in (first, later)
        for v in trials["runs"]
        if v["arm"] in ARMS
    }
    if set(old) != set(product(SEEDS, ARMS)) or len({tuple(v["vocab"]) for v in old.values()}) != 1:
        raise ValueError("missing reference or varying neuron identities")
    for run in data["runs"]:
        check_match(old[run["seed"], run["arm"]], run)
    return dict(first, runs=[old[key] for key in product(SEEDS, ARMS)])


def decompose(a, b, c, d):
    """Integer doubles of the graph, experience and interaction contrasts, in that order."""
    return a + b - c - d, a - b + c - d, a - b - c + d


def square(same, swapped, pair, measure, arm):
    first, second = pair

    def outcome(grid, seed):
        def read(name):
            return grid[seed, name][measure]

        return read("verb") - read("plain") if arm == "benefit" else read(arm)

    return (
        outcome(same, first),
        outcome(swapped, second),
        outcome(swapped, first),
        outcome(same, second),
    )


def evaluate(squares):
    cols = list(zip(*squares, strict=True))
    if len(cols) != 4:
        raise ValueError("expected at least one full block")
    effect = list(zip(*(decompose(*row) for row in squares), strict=True))
    graph, experience, interaction = effect
    # Leave all four cells of each block together under resampling.
    signed = [sum(ds) / 2 for ds in effect]
    if sum(signed[:2]) != sum(cols[0]) - sum(cols[3]):
        raise ValueError("unbalanced assignment")
    magnitude = [sum(abs(d) for d in ds) / 2 for ds in effect]
    diff = [a - b for a, b in zip(graph, experience, strict=True)]
    bounds = [d / 2 for d in u.bootstrap(diff)]
    winners = Counter(
        (abs(a) > abs(b)) - (abs(a) < abs(b)) for a, b in zip(graph, experience, strict=True)
    )
    return {
        "corners": list(map(sum, cols)),
        "signed": signed,
        "absolute": magnitude,
        "gap": signed[0] - signed[1],
        "bounds": bounds,
        "wins": [winners[v] for v in (1, 0, -1)],
        "interactions": sum(abs(d) >= 48 for d in interaction),
    }


def repeatability(squares):
    """Exploratory stability across schedules (rows) and networks (columns)."""
    if not squares:
        raise ValueError("empty square list")

    def pairs(positions):
        changes = [(q[i], q[j]) for q in squares for i, j in positions]
        return {
            "both_positive": sum(min(x) > 0 for x in changes),
            "both_24": sum(min(x) >= 24 for x in changes),
            "opposite": sum(a * b < 0 for a, b in changes),
            "worst_sum": sum(min(x) for x in changes),
        }

    values = [v for square in squares for v in square]
    energy = [
        sum(v * v for v in group) / 4
        for group in zip(*(decompose(*q) for q in squares), strict=True)
    ]
    return {
        "energy": energy,
        "signs": [sum((v > 0) - (v < 0) == s for v in values) for s in (1, 0, -1)],
        "fixed_graph": pairs(((0, 1), (2, 3))),
        "fixed_experience": pairs(((0, 2), (1, 3))),
    }


def describe(data):
    ref = reference(data)
    standard = x.verify(ref, ARMS, SEEDS, t.settings, t.a.batches)
    swapped = x.verify(data, ARMS, SEEDS, settings, t.a.batches)
    results = {}
    for measure, arm in product(("joint", u.q.ROWS, u.q.SINGLE), (*ARMS, "benefit")):
        values = [square(standard, swapped, pair, measure, arm) for pair in PAIRS]
        estimates = evaluate(values)
        print(measure, arm, estimates)
        results[measure, arm] = estimates
        if measure == "joint" and arm == "benefit":
            print("exploratory", repeatability(values))
            for pair, row in zip(PAIRS, values, strict=True):
                print("block", *pair, *row, "x2", *decompose(*row))
    x.w.costs(data["runs"])
    print(
        "stream",
        sum(v["stream"]["costs"]["cpu_s"] for v in data["runs"]),
        max(v["stream"]["costs"]["peak_rss_kib"] for v in data["runs"]),
    )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--resume-grid", action="store_true")
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    if args.resume_grid and not args.train:
        cli.error("--resume-grid requires --train")
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs, args.resume_grid))
    describe(r.read(args.archive))
