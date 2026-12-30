"""Train the same four histories at a time, contrasting either verbs or ordinal words."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_rule_german as x

r, w, s = x.r, x.w, x.s
SEEDS = x.SEEDS
AXES = ("verb", "rank", "both")
ARMS = {f"{axis}-{term}": (term, axis) for axis, term in product(AXES, ("plain", "contrast"))}


def widths(seed, n=s.UPDATES):
    if n <= 0 or n % 12:
        raise ValueError("use complete lesson blocks")
    return w.arrange(
        [1] * (n // 2) + [k for k in (2, 3, 6) for _ in range(n // 6)], seed, "square/german"
    )


def order(axis, step):
    if axis == "both":
        axis = ("verb", "rank")[step % 2]
    if axis == "rank":
        return x.DIRECTIVES
    if axis == "verb":
        return tuple((v, k) for k, v in x.DIRECTIVES)
    raise ValueError(axis)


def batches(seed, axis, n=s.UPDATES):
    words = s.inputs(seed, "repeat", n // 2)
    result = []
    for i, width in enumerate(widths(seed, n)):
        batch = []
        for j in range(0, 6, width):
            row = words[6 * i + j : 6 * i + j + width]
            count = w.arrange(range(1 + width // 3), seed, f"square/revise/{i}/{j}")[0]
            more = w.arrange(range(1, width), seed, f"square/when/{i}/{j}")[:count]
            at = (0, *sorted(more))
            cues = [w.arrange(x.DIRECTIVES, seed, f"square/what/{i}/{j}/{q}")[0] for q in at]
            for a, b in order(axis, i):
                batch.extend(x.trajectory(row, at, [(v ^ a, k ^ b) for v, k in cues]))
        result.append(tuple(batch))
    return result


def settings(seed, spec):
    term, axis = spec
    order(axis, 0)
    args = x.settings(seed, ("fast", "mix"))
    args[args.index("--turns") + 1] = ",".join(map(str, widths(seed)))
    if term == "contrast":
        args += ["--contrast-prefix", "1", "1", "1"]
    elif term != "plain":
        raise ValueError(term)
    return args


def mass(batch, n):
    if len(batch) != 24 or n not in (1, 2, 3, 6):
        raise ValueError("invalid turn lengths")
    result = 0
    for i in range(0, 24, 2 * n):
        for a, b in zip(batch[i : i + n], batch[i + n : i + 2 * n], strict=True):
            if a.prompt[-4:] != b.prompt[-4:] or a.answer[1:] != "." or b.answer[1:] != ".":
                raise ValueError("unmatched questions")
            result += a.answer[0] != b.answer[0]
    return result


def verify_mass(record, term, series, lengths):
    total = 0
    start = 0
    for row in record["curve"]:
        end = int(row["update"])
        if not start < end <= len(series) or int(row["targets"]) != end * 48:
            raise ValueError("wrong reporting interval")
        expected = sum(mass(series[i], lengths[i]) for i in range(start, end))
        if term == "contrast":
            if (
                "train_objective" not in row
                or int(row["interval_mass"]) != 48 * (end - start) + expected
            ):
                raise ValueError("paired supervision budget differs")
            total += expected
        elif "train_nll" not in row or "interval_mass" in row:
            raise ValueError("unexpected contrast weight")
        start = end
    if start != len(series):
        raise ValueError("incomplete training")
    return total


def train(root, binary, jobs, resume=False):
    return x.train_cached(root, binary, jobs, ARMS, SEEDS, settings, batches, resume)


def describe(source, arms=ARMS, seeds=SEEDS):
    by = x.describe(source, arms, seeds, settings, batches)
    previous = None
    for run in source["runs"]:
        seed, name = run["seed"], run["arm"]
        term, axis = arms[name]
        if (seed, axis) != previous:
            series = batches(seed, axis)
            lengths = widths(seed)
            previous = seed, axis
        extra = verify_mass(run, term, series, lengths)
        c = by[seed, name]
        print(
            "graph", seed, name, extra, c[4, "novel", "all"], c["sequence", 8, "full"], c["joint"]
        )

    return by


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--resume-grid", action="store_true")
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", default=3, type=int)
    v = cli.parse_args()
    if v.resume_grid and not v.train:
        cli.error("--resume-grid requires --train")
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs, v.resume_grid))
    describe(r.read(v.archive))
