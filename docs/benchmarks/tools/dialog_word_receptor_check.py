"""Independent 2x2x2 check of neutral lead, slow state and receptor feedback."""

import argparse
from pathlib import Path

import dialog_word_receptor_feedback as x

p, r, o = x.p, x.r, x.o
SEEDS = range(16868, 16888)
ARMS = {
    name: (k, m, n)
    for name, (k, m, n) in x.ARMS.items()
    if k in ("within-learn", "within-negative") and m in ("quiet", "cue") and n in (0, 1)
}
MAIN = "within-negative-cue-f1"
CONTROL = ("within-negative-cue-f0", "within-negative-quiet-f1", "within-learn-cue-f1")


def train(root, binary, jobs):
    return p.train(root, binary, jobs, arms=ARMS, seeds=SEEDS, design=x.design)


def assess(rows):
    by = {}
    for k in ARMS:

        def count(s, key=k):
            grid = rows[s, key, "issued"]
            return [
                len(o.intersection(grid, a, b))
                for a, b in (
                    (p.STARTS[:3], p.DELAYS[:3]),
                    (p.STARTS, p.DELAYS[:3]),
                    (p.STARTS[:3], p.DELAYS),
                )
            ]

        sizes = [count(s) for s in SEEDS]
        by[k] = [z[0] for z in sizes]
        print(k, *(sum(v) for v in zip(*sizes, strict=True)), sum(v >= 6 for v in by[k]), by[k])
    for k in ARMS:
        if ARMS[k][1] == "cue":
            removed = sum(
                len(o.intersection(rows[s, k, "removed"], p.STARTS[:3], p.DELAYS[:3]))
                for s in SEEDS
            )
            print("removed", k, removed)
    for k in CONTROL:
        delta = [a - b for a, b in zip(by[MAIN], by[k], strict=True)]
        wins = sum(d > 0 for d in delta)
        print("versus", k, sum(delta), wins, delta.count(0), sum(delta) >= 36 and wins >= 12)
    print("reliability", sum(v >= 6 for v in by[MAIN]) >= 16)
    return by


def verify(data):
    runs = {}
    for v in data["runs"]:
        seed = v["seed"]
        _, m, _ = ARMS[v["arm"]]
        tag = (v["plan"], v["train"])
        if tag != runs.setdefault((seed, m), tag) or any(
            (row["neurons"], row["edges"]) != ("54", "945") for row in v["curve"]
        ):
            raise ValueError("unmatched exposure or graph budget")
    return assess(p.scores(data, ARMS, SEEDS, x.design))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    verify(r.read(v.archive))
