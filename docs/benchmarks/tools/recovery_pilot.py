"""Explore the acquisition ceiling before a retention experiment. CPU only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles
import dialog_word_steps as steps
from recovery.schedule import batches, settings
from recovery.tasks import ALPHABET, WORLDS, World

BINARY = Path("target/release/examples/neural_dialog")


def measure(root, seed, mapping, style, passes, core, ticks, rate, wait):
    world = World(seed, mapping)
    dest = root / f"{seed}-{mapping}-{style}"
    epochs = 8
    sequence = list(batches(world, "A", passes, style=style))
    opts = settings(seed, epochs, core=core, ticks=ticks, rate=rate, wait=wait)
    run = steps.execute(dest, BINARY, sequence, epochs, opts)
    cases = world.panel("A", "valid") + world.panel("A", "novel-valid")
    known = len(world.panel("A", "valid"))
    series = []
    for epoch in (2, 4, 6, 8):
        path, cost = steps.freeze(BINARY, dest, epoch)
        values = steps.predict(BINARY, path, cases, ALPHABET, wait=wait)
        if epoch == epochs and values["sha256"] != run["final"]:
            raise ValueError("final checkpoint mismatch")
        series.append(dict(epoch=epoch, freeze=cost, **values))
        out = steps.decode(values, cases, ALPHABET)
        counts = []
        for panel in (cases[:known], cases[known:]):
            for k in sorted({q.kind for q in panel}):
                tests = [q for q in panel if q.kind == k]
                counts.append(round(sum(out[q.prompt] == q.answer for q in tests) / len(tests), 3))
        print(seed, mapping, style, epoch, *counts, flush=True)
    artifact = dict(seed=seed, mapping=mapping, style=style, passes=passes,
                    observations=series, **run)
    dialog_roles.write(dest / "pilot.json.gz", artifact)
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[18001, 18002, 18003])
    parser.add_argument("--worlds", nargs="+", choices=WORLDS, default=WORLDS)
    parser.add_argument("--styles", nargs="+", default=["contrast"])
    parser.add_argument("--passes", type=int, default=32)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--core", type=int, default=32)
    parser.add_argument("--ticks", type=int, default=1)
    parser.add_argument("--wait", type=int, default=2)
    parser.add_argument("--rate", type=float, default=0.005)
    args = parser.parse_args()
    args.root.mkdir()
    print("seed mapping style epoch known_alias known_fact known_rule new_alias new_rule", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = [
            pool.submit(measure, args.root, seed, mapping, style, args.passes, args.core,
                        args.ticks, args.rate, args.wait)
            for seed, mapping, style in product(args.seeds, args.worlds, args.styles)
        ]
        rows = [f.result() for f in futures]
    dialog_roles.write(args.root / "pilot.json.gz", dict(version=1, runs=rows))


if __name__ == "__main__":
    main()
