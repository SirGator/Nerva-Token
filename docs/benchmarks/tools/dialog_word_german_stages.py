"""Does retaining the first decision help a direct graph learn natural verb endings?"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_german as g
import dialog_word_steps as w

b = g.b
WIDTH = 612
LENGTHS = {
    "late": (1, 1, 1, 1, 1, 1, 6, 6),
    "steps": (1, 1, 1, 1, 1, 3, 4, 6),
    "parallel": (1, 1, 1, 1, 1, 1, 6, 6),
    "shuffle": (1, 1, 1, 1, 1, 1, 6, 6),
    "early": (1, 1, 1, 1, 1, 1, 6, 6),
    "spaced": (1, 1, 1, 1, 1, 1, 6, 6),
}
ARMS = {f"{kind}-{ticks}": (kind, ticks) for ticks, kind in product((1, 2), LENGTHS)}


def content(seed, arm):
    return g.content(seed, "german")


def settings(seed, arm):
    return g.settings(seed, "german" if ARMS[arm][1] == 1 else "two")


def training(seed, arm, items):
    kind = ARMS[arm][0]
    full = g.training(seed, "german", items)
    seq = [
        tuple(w.Case(r.prompt, r.answer[: LENGTHS[kind][j // WIDTH]]) for r in v)
        for j, v in enumerate(full)
    ]
    # Only reorder fine-tuning, after the three-phase schedule has frozen structure.
    half = len(seq) // 2
    tail = seq[half:]
    if kind == "shuffle":
        tail = w.arrange(tail, seed, "length/mixed")
    elif kind == "early":
        tail = tail[2 * WIDTH :] + tail[: 2 * WIDTH]
    elif kind == "spaced":
        tail = (
            tail[:WIDTH] + tail[2 * WIDTH : 3 * WIDTH] + tail[WIDTH : 2 * WIDTH] + tail[3 * WIDTH :]
        )
    elif kind == "parallel":
        tail = [v for pair in zip(tail[: 2 * WIDTH], tail[2 * WIDTH :], strict=True) for v in pair]
    return seq[:half] + tail


def one(root, binary, arm, seed):
    items = content(seed, arm)
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        g.panel(items),
        training(seed, arm, items),
        settings(seed, arm),
        g.EPOCHS,
        g.ALPHABET,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(b.SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    take = g.verify_study(data, ARMS, content, training, settings, lambda _: g.VERB)
    checkpoints = {}
    for run in data["runs"]:
        seed, arm = run["seed"], run["arm"]
        kind, ticks = ARMS[arm]
        seq = training(seed, arm, content(seed, arm))
        ref = training(seed, "late-1", content(seed, arm))
        assert seq[:2448] == ref[:2448]
        assert Counter(q.prompt for q in chain.from_iterable(seq)) == Counter(
            q.prompt for q in chain.from_iterable(ref)
        )
        if kind != "steps":
            assert Counter(seq) == Counter(ref)
        last = run["curve"][-1]
        assert (int(last["targets"]), int(last["transitions"])) == (
            18 * 24 * WIDTH,
            5052672 + 10 * 24 * WIDTH,
        )
        for j in range(4):
            digest = run["observations"][j]["sha256"]
            assert checkpoints.setdefault((seed, ticks, j), digest) == digest
    return take


def describe(data):
    take = verify(data)
    g.print_metrics(take, data)
    print("first letter, complete groups by epoch, per-seed groups at end")
    for a, runs in take.items():
        print(
            a,
            *(
                f"{x['all_first']}/{x['complete']}"
                for x in (b.aggregate(runs, "novel", j) for j in range(8))
            ),
            *(g[-1]["novel"]["complete"] for g in runs),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive))
