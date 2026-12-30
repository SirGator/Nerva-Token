"""Replay the original paired comparison with the explicit trajectory-order option."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random

import dialog_word_rule_partners as t

q, x, r = t.q, t.x, t.r
ARMS = {name: t.ARMS[name] for name in ("plain", "verb")}
SEEDS = q.SEEDS
DATA = Path(__file__).resolve().parents[1] / "dialog-words"
ORIGINAL = DATA / "rule-axis-check.json.gz"
SECOND = DATA / "rule-partners.json.gz"


def train(root, binary, jobs, resume=False):
    return x.train_cached(root, binary, jobs, ARMS, SEEDS, t.settings, t.a.batches, resume)


def strip_times(curve):
    return [{k: v for k, v in row.items() if k != "seconds"} for row in curve]


def identical(a, b):
    keys = ("train", "plan", "lexicon", "vocab", "counts", "final")
    stages = ("sha256", "bytes", "ids", "questions")
    return (
        all(a[k] == b[k] for k in keys)
        and strip_times(a["curve"]) == strip_times(b["curve"])
        and all(
            old[k] == new[k]
            for old, new in zip(a["observations"], b["observations"], strict=True)
            for k in stages
        )
        and all(a["stream"][k] == b["stream"][k] for k in ("inputs", "records"))
    )


def bootstrap(values, n=20000):
    """Resample complete paired starts. Values are signed group counts."""
    rng = Random(17028)
    draws = sorted(sum(rng.choices(values, k=len(values))) for _ in range(n))
    return draws[n // 40], draws[n - 1 - n // 40]


def summarize(label, by, seeds):
    for k, n in (("joint", 72), (q.ROWS, 144), (q.SINGLE, 12)):
        counts = [sum(by[s, a][k] for s in seeds) for a in ARMS]
        delta = [by[s, "verb"][k] - by[s, "plain"][k] for s in seeds]
        paired = Counter((d > 0) - (d < 0) for d in delta)
        total = n * len(seeds)
        print(
            label,
            k,
            *counts,
            total,
            *(paired[v] for v in (1, 0, -1)),
            *(round(100 * d / total, 2) for d in (sum(delta), *bootstrap(delta))),
        )


def describe(data):
    first, second = r.read(ORIGINAL), r.read(SECOND)
    if data["engine"] != second["engine"]:
        raise ValueError("the two groups require identical runtime")
    by = x.verify(data, ARMS, SEEDS, t.settings, t.a.batches)
    later = x.verify(second, t.ARMS, t.SEEDS, t.settings, t.a.batches)
    old = {(v["seed"], v["arm"]): v for v in first["runs"]}
    n = 0
    for v in data["runs"]:
        seed, name = v["seed"], v["arm"]
        arm = "verb-plain" if name == "plain" else "verb-contrast"
        source = old[seed, arm]
        if source["settings"] != t.a.settings(seed, q.ARMS[arm]):
            raise ValueError("original training settings")
        if not identical(source, v):
            raise ValueError(f"replay differs on {seed}, {arm}")
        n += len(v["observations"])
    print("identical models", n, "runs", len(data["runs"]))
    summarize("first", by, SEEDS)
    summarize("second", later, t.SEEDS)
    summarize("pooled", by | later, [*SEEDS, *t.SEEDS])
    x.w.costs(data["runs"])
    print(
        "stream",
        sum(v["stream"]["costs"]["cpu_s"] for v in data["runs"]),
        max(v["stream"]["costs"]["peak_rss_kib"] for v in data["runs"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--resume-grid", action="store_true")
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", default=3, type=int)
    args = cli.parse_args()
    if args.resume_grid and not args.train:
        cli.error("--resume-grid requires --train")
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs, args.resume_grid))
    describe(r.read(args.archive))
