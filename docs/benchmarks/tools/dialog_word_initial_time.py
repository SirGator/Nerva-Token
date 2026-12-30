"""Train with a constant or varying quiet period before the first stimulus."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_jitter as j

m, r = j.m, j.r
PATTERNS = {
    "one": (1,),
    "edge": (0, 2),
    "range": (0, 1, 2),
    "rare": (0, 0, 3),
    "three": (3,),
    "wide": (0, 1, 2, 3, 4, 8),
}
ARMS = {
    f"{key}-{label}": (values, start)
    for (label, start), (key, values) in product(
        (("late", m.HALF + 1), ("all", 1)), PATTERNS.items()
    )
}


def extra_ticks(arm):
    values, start = ARMS[arm]
    count, partial = divmod(m.HALF * 2 + 1 - start, len(values))
    if partial:
        raise ValueError("unbalanced start delays")
    return count * sum(values)


def prepare(seed, arm):
    delays, start = ARMS[arm]
    seq, opts, code, indices = j.tail.prepare(seed, "finish")
    return seq, opts + ["--quiet-start", ",".join(map(str, delays)), str(start)], code, indices


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, tuple(arms), seeds, design=prepare)


def verify(data):
    if tuple(data["arms"]) != tuple(ARMS) or tuple(data["seeds"]) != tuple(m.z.SEEDS):
        raise ValueError("incomplete quiet-time design")
    by = m.n.verify_design(data, prepare, m.words, set(), full=True)
    for seed in data["seeds"]:
        items = [run for run in data["runs"] if run["seed"] == seed]
        if len({(run["train"], run["plan"], run["lexicon"]) for run in items}) != 1:
            raise ValueError("changed examples or batches")
    for arm in data["arms"]:
        first = ARMS[arm][1]
        if extra_ticks(arm) != (m.HALF * 2 + 1 - first) * (
            3 if arm.startswith(("wide-", "three-")) else 1
        ):
            raise ValueError("uneven training time")
    return by


def transfer(data, measurements):
    from collections import Counter

    import dialog_word_onset as o

    def labels(delays):
        return tuple(f"quiet-{d}" if d else "natural" for d in sorted(set(delays)))

    total = {}
    print("arm seed own with-zero 012 0123 01234 prefix-one")
    for run, obs in zip(data["runs"], measurements["runs"], strict=True):
        arm = run["arm"]
        rows = o.rhythm.grid(run, obs, data["engine"], o.before)
        own = ARMS[arm][0]
        if len(rows) != 192:
            raise ValueError("unexpected schedules")
        schedules = [labels(v) for v in (own, (*own, 0), range(3), range(4), range(5))]
        schedules.append(("quiet-1", "gap-3", "gap-4", "gap-6"))
        pairs = [o.stable(rows, s)[0] for s in schedules]
        print(arm, run["seed"], *pairs)
        total.setdefault(arm, Counter()).update(dict(enumerate(pairs)))
    for arm, values in total.items():
        print(arm, "all", *values.values())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--onset", type=Path)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs))
    data = r.read(args.archive)
    if args.prior:
        j.compare(data, r.read(args.prior), starts={k: v[1] for k, v in ARMS.items()}, extra=3)
    m.describe(data, audit=verify)
    if args.onset:
        transfer(data, r.read(args.onset))
