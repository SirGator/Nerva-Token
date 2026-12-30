"""Separate inter-stimulus gaps and preparation at a fixed direct feedback timing."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_serial_temperature as a

t, h, w, r, b, s, x = a.t, a.h, a.w, a.r, a.b, a.s, a.x
GATES = {"strong": (-4, 8, -0.5), "mild": (-1, 4, -0.5)}
CLOCKS = {"fast": (0, 0), "before": (1, 0), "after": (0, 1), "both": (1, 1)}
ARMS = {f"{g}-{c}": (g, c) for g, c in product(GATES, CLOCKS)}
PASSES = 4
EPOCHS = 4


def settings(seed, arm):
    gate, clock = ARMS[arm]
    before, after = CLOCKS[clock]
    args = w.recipe(seed, EPOCHS, core=24, degree=20, ticks=1, gate=GATES[gate])
    if before:
        args += ["--input-pauses", "even", "4", "1"]
    if after:
        args += ["--response-wait", "1"]
    return args, before


def program(seed, arm):
    parts = h.partitions(seed)
    plan = h.batches(seed, "balanced", parts) * PASSES
    return parts, plan, *settings(seed, arm)


def one(root, binary, arm, seed):
    parts, plan, args, wait = program(seed, arm)
    return b.run_graph(root, binary, arm, seed, h.pool(parts), plan, args, EPOCHS, input_wait=wait)


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as worker:
        tasks = [worker.submit(one, root, binary, c, v) for v, c in product(s.SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in tasks],
        }


def verify(data):
    if data["version"] != 1:
        raise ValueError("unrecognized onset archive")
    results = {name: [] for name in ARMS}
    for (v, c), run in zip(product(s.SEEDS, ARMS), data["runs"], strict=True):
        parts, batches, opts, wait = program(v, c)
        p = h.pool(parts)
        b.check_run(data, run, c, v, batches, opts, EPOCHS, p, input_wait=wait)
        stages = []
        for obs in run["observations"]:
            y = w.decode(obs, b.questions(p))
            stages.append(x.row({k: s.score(g, y) for k, g in parts.items()}))
        results[c].append(stages)
    return results


def report(data):
    out = verify(data)
    for name, runs in out.items():
        epochs = [sum(stage, Counter()) for stage in zip(*runs, strict=True)]
        end = epochs[-1]
        print(name, "ABA", *[c["outer"] for c in epochs], "full", *[c["full"] for c in epochs])
        print(
            name,
            *(
                end[k]
                for k in (
                    "single",
                    "pair",
                    "triple",
                    "front",
                    "outer",
                    "back",
                    "same",
                    "novel",
                    "full",
                    "longer",
                )
            ),
            a.candidate(end),
        )
    print(
        "after minus both",
        *a.contrast(*([r[-1] for r in out["strong-" + clock]] for clock in ("both", "after"))),
    )
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs))
    report(r.read(args.archive))
