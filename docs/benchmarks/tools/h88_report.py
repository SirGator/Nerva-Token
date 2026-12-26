"""Audit matched H88 schedules and score greedy continuations and token efficiency."""

import argparse
import csv
from collections import Counter
from itertools import product
from math import isfinite
from pathlib import Path

from h85_report import TARGETS, tab
from h85_transfer import FILLERS, STORIES

SEEDS = range(12801, 12811)
FIXED = {"Curriculum": "0123", "Interleaved": "0213", "Reverse": "2301"}
ARMS = ("Random", *FIXED)
BLOCKS = range(5)
INPUTS, FIT = 5500, 4475
CASES = len(STORIES) * len(TARGETS)
HEADER = "seed season animal arm block order gradient_tokens fit_tokens loss filler story generated".split()


def random_orders(seed):
    """Match the four Fisher-Yates permutations in the Rust generator."""
    state = seed + 88000
    mask = (1 << 64) - 1
    for _ in BLOCKS[1:]:
        ids = list("0123")
        for i in (3, 2, 1):
            state = (state + 0x9E3779B97F4A7C15) & mask
            x = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
            j = (x ^ (x >> 31)) % (i + 1)
            ids[i], ids[j] = ids[j], ids[i]
        yield "".join(ids)


def read(path):
    schedules = {s: ["-", *random_orders(s)] for s in SEEDS}
    cells = {key: Counter() for key in product(SEEDS, ARMS, FILLERS, BLOCKS)}
    losses, seen, starts, final = {}, set(), {}, {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if next(reader, None) != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            try:
                seed, season, animal, arm, block, order, inputs, fit, loss, filler, story, output = row
                seed, block, story = map(int, (seed, block, story))
                case = (season, animal)
                key = (seed, arm, filler, block)
                if key not in cells or case not in TARGETS or story not in STORIES:
                    raise ValueError("unknown condition")
                record = (key, case, story)
                if record in seen:
                    raise ValueError(f"duplicate {record}")
                seen.add(record)
                expected = "-" if block == 0 else FIXED.get(arm, schedules[seed][block])
                if order != expected or int(inputs) != block * INPUTS or int(fit) != FIT:
                    raise ValueError("order or budget mismatch")
                value = float(loss)
                if not isfinite(value) or value < 0 or losses.setdefault((seed, case, arm, block), value) != value:
                    raise ValueError("invalid or inconsistent fit loss")
                words = tuple(output.split())
                if len(words) != 7 or " ".join(words) != output:
                    raise ValueError("expected seven space-separated tokens")
                if block == 0:
                    start = (value, words)
                    if starts.setdefault((seed, case, filler, story), start) != start:
                        raise ValueError("different initial models")
                target = TARGETS[case]
                c = cells[key]
                c["n"] += 1
                c["animal"] += words[0] == target[0]
                c["season"] += words[4] == target[4]
                c["exact"] += words == target
                if block == 4:
                    final.setdefault((seed, filler, case, story), {})[arm] = words == target
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    for key, counts in cells.items():
        if counts["n"] != CASES:
            raise ValueError(f"incomplete {key}")
    for (seed, filler, _, _), hit in final.items():
        for arm in FIXED:
            c = cells[seed, arm, filler, 4]
            c["gained"] += hit[arm] and not hit["Random"]
            c["lost"] += hit["Random"] and not hit[arm]
    return cells


def curve(cells, arm, filler):
    return [100 * sum(cells[s, arm, filler, b]["exact"] for s in SEEDS) / (CASES*len(SEEDS)) for b in BLOCKS]


def changes(cells, arm, filler):
    return [cells[s, arm, filler, 4]["exact"] - cells[s, "Random", filler, 4]["exact"] for s in SEEDS]


def efficiency(quality):
    gain = quality[-1] - quality[0]
    area = (2 * sum(quality) - quality[0] - quality[-1]) / 8
    return gain, 1000*gain/(4*INPUTS), 1000*gain/(8*INPUTS + FIT), area


def report(cells):
    tab("filler", "arm", "block", "gradient_tokens", "forward_including_probes", "n",
        "animal_pct", "season_pct", "exact_pct")
    for filler, arm, block in product(FILLERS, ARMS, BLOCKS):
        row = sum((cells[s, arm, filler, block] for s in SEEDS), Counter())
        tab(filler, arm, block, INPUTS*block, 2*INPUTS*block + FIT*(block+1), row["n"],
            *(f"{100*row[m]/row['n']:.3f}" for m in ("animal", "season", "exact")))
    tab("filler", "arm", "gain_pp", "pp_per_1k_gradient", "pp_per_1k_training_forward", "mean_curve_pct")
    for filler, arm in product(FILLERS, ARMS):
        tab(filler, arm, *(f"{x:.4f}" for x in efficiency(curve(cells, arm, filler))))
    tab("filler", "arm_vs_random", "role", "gain_pp", "seeds_ge_5pp", "decision",
        "only_arm", "only_random", *(f"pp_{s}" for s in SEEDS))
    for filler, arm in product(FILLERS, FIXED):
        gains = changes(cells, arm, filler)
        count = sum(100*x >= 5*CASES for x in gains)
        primary = (filler, arm) == ("Balanced", "Interleaved")
        decision = ("pass" if count >= 8 else "fail") if primary else "-"
        final = sum((cells[s, arm, filler, 4] for s in SEEDS), Counter())
        tab(filler, arm, "primary" if primary else "diagnostic", f"{100*sum(gains)/(CASES*len(SEEDS)):.3f}",
            f"{count}/{len(SEEDS)}", decision, final["gained"], final["lost"], *(f"{100*x/CASES:.3f}" for x in gains))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    report(read(parser.parse_args().data))
