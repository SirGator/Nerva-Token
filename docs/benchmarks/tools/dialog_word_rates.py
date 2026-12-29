"""Cross the phase timing with a matched sum of learning rates, writing and structure."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_extended as x
import dialog_word_names as n
import dialog_word_reversal as rev
import dialog_word_steps as w

SEEDS = range(16708, 16728)
SCHEDULE = {
    "early-small": (612, 1224, 0.005),
    "late-small": (1224, 1836, 0.005 * 19 / 27),
    "early-large": (612, 1224, 0.005 * 27 / 19),
    "late-large": (1224, 1836, 0.005),
}
ARMS = {
    f"{kind}-{structure}-{scale}": (kind, structure, scale)
    for kind, structure, scale in product(SCHEDULE, ("fixed", "plastic"), (0.65, 0))
}


def settings(seed, arm):
    kind, structure, scale = ARMS[arm]
    a, z, rate = SCHEDULE[kind]
    return w.recipe(
        seed,
        4,
        core=32,
        degree=24,
        ticks=1,
        writes=scale,
        rate=rate,
        plastic=structure == "plastic",
    ) + ["--response-wait", "2", "--phase-ends", str(a), str(z)]


def one(root, binary, arm, seed):
    opts = settings(seed, arm)
    return b.run_graph(
        root, binary, arm, seed, n.panels(seed, "normal"), x.batches(seed, "B"), opts, 4
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    take = {}
    counters = {}
    for seed in SEEDS:
        panels = n.panels(seed, "normal")
        seq = x.batches(seed, "B")
        for arm, (kind, structure, _scale) in ARMS.items():
            pos = len(ARMS) * (seed - SEEDS.start) + list(ARMS).index(arm)
            run = data["runs"][pos]
            a, z, rate = SCHEDULE[kind]
            assert (
                abs(
                    (a + 0.5 * (z - a) + 0.2 * (2448 - z)) * rate
                    - (5.814 if "small" in kind else 8.262)
                )
                < 1e-8
            )
            rows = b.check_run(data, run, arm, seed, seq, settings(seed, arm), 4, panels)
            rev.detail(rows, run["observations"], panels, seed)
            steps = []
            for point in run["curve"]:
                j = int(point["update"])
                assert point["phase"] == (
                    "Development" if j <= a else "Consolidation" if j <= z else "FineTuning"
                )
                if structure == "fixed":
                    assert (int(point["neurons"]), int(point["edges"])) == (54, 945)
                steps.append(j)
            assert steps == sorted(set(steps)) and {a, z, 2448}.issubset(steps)
            last = run["curve"][-1]
            counters.setdefault(arm, []).append(
                tuple(int(last[k]) for k in ("neurons", "edges", "born", "formed", "pruned"))
            )
            take.setdefault(arm, []).append(rows)
    assert len(data["runs"]) == len(SEEDS) * len(ARMS)
    return take, counters


def describe(data):
    values, counters = verify(data)
    scores = {}
    print(
        "arm hits, complete, reverse, remaining, starts reliable, min..max neurons/edges/born/formed/pruned"
    )
    for mode, runs in values.items():
        x, z = (b.aggregate(runs, part) for part in ("novel", "novel-reverse"))
        scores[mode] = [j[-1]["novel-reverse"]["complete"] for j in runs]
        reliable = sum(
            r >= 10 and j[-1]["novel"]["complete"] - r >= 114
            for r, j in zip(scores[mode], runs, strict=True)
        )
        print(
            mode,
            x["exact"],
            x["complete"],
            z["complete"],
            x["complete"] - z["complete"],
            reliable,
            *(f"{min(v)}..{max(v)}" for v in zip(*counters[mode], strict=True)),
        )

    def diff(a, z, confirm=False):
        delta = [i - j for i, j in zip(scores[a], scores[z], strict=True)]
        gain = sum(delta)
        won = sum(d > 0 for d in delta)
        remaining = b.aggregate(values[a])["complete"] - sum(scores[a])
        print(
            a,
            z,
            gain,
            won,
            delta.count(0),
            sum(d < 0 for d in delta),
            remaining,
            (gain >= 48 and won >= 12 and remaining >= 2280) if confirm else "explore",
        )

    for tag in ("fixed-0.65", "fixed-0", "plastic-0.65", "plastic-0"):
        tested = tag == "fixed-0.65"
        diff("late-large-" + tag, "early-large-" + tag, tested)
        diff("early-large-" + tag, "early-small-" + tag, tested)
        diff("late-small-" + tag, "early-small-" + tag)
    w.costs(data["runs"])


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
