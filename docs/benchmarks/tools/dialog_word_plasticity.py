"""Factorial test of existing developmental mechanisms on independent starts."""

import argparse
import statistics
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_binding_check as check
import dialog_word_steps as w

SEEDS = range(16588, 16608)
FLAGS = ("oja", "growth", "formation", "pruning")
MASKS = range(16)


def profile(mask):
    return [s for bit, s in enumerate(FLAGS) if mask & (1 << bit)]


def name(mask):
    return "".join(s[0].upper() for s in profile(mask)) or "fixed"


def settings(seed, mask):
    return b.recipe(seed, "growth" if mask else "pause") + (
        ["--plasticity", ",".join(profile(mask))] if mask else []
    )


def one(root, binary, mask, seed):
    return b.run_graph(
        root,
        binary,
        name(mask),
        seed,
        b.panels(seed, "bind"),
        check.batches(seed, "first"),
        settings(seed, mask),
        b.EPOCHS,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(SEEDS, MASKS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def trajectory(run, mask):
    before = None
    for t in run["curve"]:
        step = int(t["update"])
        phase = "Development" if step <= 540 else "Consolidation" if step <= 1080 else "FineTuning"
        assert t["phase"] == phase
        n, k, g, r, f, p, l = (
            int(t[key])
            for key in ("neurons", "edges", "born", "relays", "formed", "pruned", "retired")
        )
        assert n == 54 + g and k == 945 + r + f - p and l == 0 and r == 2 * g
        assert (mask & 2 or g == 0) and (mask & 4 or f == 0) and (mask & 8 or p == 0)
        if before is not None:
            assert step > before[0]
            assert g >= before[1] and f >= before[2] and p >= before[3]
            if step > 540:
                assert g == before[1]
            if step > 1080:
                assert (f, p) == before[2:]
        before = (step, g, f, p)
    assert before[0] == 2160


def verify(data):
    take = {}
    plans = {}
    for (seed, mask), run in zip(product(SEEDS, MASKS), data["runs"], strict=True):
        if seed not in plans:
            plans[seed] = check.batches(seed, "first")
        stats = b.check_run(
            data,
            run,
            name(mask),
            seed,
            plans[seed],
            settings(seed, mask),
            b.EPOCHS,
            b.panels(seed, "bind"),
        )
        trajectory(run, mask)
        take.setdefault(mask, []).append(stats)
    return take


def effects(scores, flags):
    # For two components: (both - first) - (second - neither).
    base = [mask for mask in MASKS if not mask & sum(flags)]

    def delta(m, active):
        if not active:
            return scores[m]
        k, *rest = active
        return delta(m | k, rest) - delta(m, rest)

    return statistics.mean(delta(m, flags) for m in base)


def describe(data):
    take = verify(data)
    scores = [
        {mask: take[mask][i][-1]["novel"]["complete"] for mask in MASKS} for i in range(len(SEEDS))
    ]
    print("mechanisms exact_train groups_train exact_new groups_new reliable minEdges maxEdges cpu")
    for mask, rows in take.items():
        a, x = (b.aggregate(rows, part) for part in ("train", "novel"))
        reliable = sum(
            j[-1]["novel"]["complete"] >= 8 and j[-1]["train"]["complete"] >= 17 for j in rows
        )
        runs = data["runs"][mask::16]
        edges = [int(t["curve"][-1]["edges"]) for t in runs]
        print(
            name(mask),
            a["exact"],
            a["complete"],
            x["exact"],
            x["complete"],
            reliable,
            min(edges),
            max(edges),
            round(sum(t["costs"]["cpu_s"] for t in runs), 2),
        )
    changes = [s[15] - s[0] for s in scores]
    better = sum(x > 0 for x in changes)
    print(
        "full - fixed", sum(changes), better, changes.count(0), sum(changes) >= 24 and better >= 12
    )
    print("main effects and pair interactions, mean groups per graph, improved/tied/declined")
    for n in (1, 2):
        for flags in combinations((1, 2, 4, 8), n):
            v = [effects(row, flags) for row in scores]
            print(
                name(sum(flags)),
                statistics.mean(v),
                sum(x > 0 for x in v),
                v.count(0),
                sum(x < 0 for x in v),
            )
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive))
