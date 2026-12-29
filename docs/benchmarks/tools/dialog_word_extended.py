"""Does longer contrast practice allow both assignments even for reversed names?"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_names as n
import dialog_word_reversal as rev
import dialog_word_steps as w
import dialog_word_transition as t

SEEDS = range(16668, 16688)
ARMS = "ABCDEFG"


def batches(seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "B":
        return n.batches(seed, "contrast")
    all_steps = t.batches(seed, "value")
    if arm == "C":
        h = n.HALF
        return all_steps[:h] + all_steps[2 * h : 3 * h] + all_steps[h : 2 * h] + all_steps[3 * h :]
    if arm == "D":
        return w.arrange(all_steps, seed, "full-duration")
    return all_steps


def settings(seed, arm):
    epochs = 4 if arm == "B" else 8
    extra = {"G": {"gate": None}, "F": {"writes": 0}}.get(arm, {})
    opts = w.recipe(seed, epochs, core=32, degree=24, ticks=2 if arm == "E" else 1, **extra)
    return opts + ["--response-wait", "1" if arm == "E" else "2"]


def one(root, binary, arm, seed):
    opts = settings(seed, arm)
    return b.run_graph(
        root, binary, arm, seed, n.panels(seed, "normal"), batches(seed, arm), opts, int(opts[0])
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
    control = None
    for (seed, arm), run in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        opts = settings(seed, arm)
        g = n.panels(seed, "normal")
        notes = b.check_run(data, run, arm, seed, batches(seed, arm), opts, int(opts[0]), g)
        rev.detail(notes, run["observations"], g, seed)
        if arm == "A":
            control = run["observations"][0]["sha256"]
        if arm in "BC":
            assert run["observations"][0]["sha256"] == control
        take.setdefault(arm, []).append(notes)
    return take


def describe(data):
    take = verify(data)
    scores = {}
    print("arm update train complete, novel hits/complete/reverse/other/reliable")
    for mode, runs in take.items():
        for i in range(1, len(runs[0]), 2):
            a, x, z = (b.aggregate(runs, part, i) for part in ("train", "novel", "novel-reverse"))
            scores[mode, i] = [
                (
                    j[i]["novel-reverse"]["complete"],
                    j[i]["novel"]["complete"] - j[i]["novel-reverse"]["complete"],
                )
                for j in runs
            ]
            reliable = sum(m >= 10 and p >= 114 for m, p in scores[mode, i])
            print(
                mode,
                612 * (i + 1),
                a["complete"],
                x["exact"],
                x["complete"],
                z["complete"],
                x["complete"] - z["complete"],
                reliable,
            )
    for u, i, v, j in [("A", 7, "B", 3), ("C", 3, "B", 3), *(("A", 7, k, 7) for k in "CDEFG")]:
        diffs = [(a - c, b - d) for (a, b), (c, d) in zip(scores[u, i], scores[v, j], strict=True)]
        gain = sum(a for a, _ in diffs)
        better = sum(a > 0 for a, _ in diffs)
        ties = sum(a == 0 for a, _ in diffs)
        remaining = sum(k for _, k in scores[u, i])
        print(
            u + str(i + 1),
            v + str(j + 1),
            gain,
            better,
            ties,
            len(diffs) - better - ties,
            sum(y for _, y in diffs),
            ("pass" if gain >= 120 and better >= 14 and remaining >= 2280 else "fail")
            if u + v == "AB"
            else "secondary",
        )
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
