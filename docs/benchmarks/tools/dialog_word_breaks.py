"""Test the very same pair over different timing variations of a definition and a question."""

import argparse
from collections import Counter
from pathlib import Path

import dialog_word_onset as o

t, r = o.rhythm, o.r
MAP = {
    0: "natural",
    1: "prefix-first",
    2: "prefix-second",
    3: "definition-before",
    4: "definition-inside",
    5: "definition-after",
    -4: "query-start",
    -3: "question-before",
    -2: "question-inside",
    -1: "question-after",
}


def extra(row):
    _, _, text, x, y = row
    if text[:x] != "Ein ":
        raise ValueError("unexpected article")
    for pos, index in ((1, x - 1), (2, x), (-4, y)):
        yield MAP[pos], text[:index], 1, text[index:]


def cases(run, engine, obs, added):
    seed, _, _, code = t.p.settings(run)
    for row in t.panel(seed):
        whole = code.encode(row[2])
        for i, (k, left, n, right) in zip((1, 2, -4), extra(row), strict=True):
            if (
                k != MAP[i]
                or n != 1
                or code.encode(left) != whole[:i]
                or code.encode(right) != whole[i:]
            ):
                raise ValueError("gap misses its training location")
    previous = t.grid(run, obs, engine)
    for item, more in zip(previous, t.grid(run, added, engine, extra), strict=True):
        if set(item) & set(more) or set(item) | set(more) != set(MAP.values()):
            raise ValueError("duplicate or missing intervention")
        item.update(more)
    return previous


def score(rows, locations):
    counts = Counter()
    for k, positions in (
        ("natural", (0,)),
        ("trained", locations),
        ("plus-zero", (0, *locations)),
        ("definition", range(6)),
        ("query", range(-3, 1)),
        ("seven", (0, 3, 4, 5, -3, -2, -1)),
        ("nine", (0, 1, 2, 3, 4, 5, -3, -2, -1)),
        ("ten", tuple(MAP)),
    ):
        orders = tuple(MAP[p] for p in set(positions))
        counts[k], counts[k + "-square"] = o.stable(rows, orders)
    return counts


def describe(source, measurements, extra_clocks):
    total = {}
    if any(len(x["engine"]) != 64 for x in (source, measurements, extra_clocks)):
        raise ValueError("missing replay engine")
    for run, obs, added in zip(
        source["runs"], measurements["runs"], extra_clocks["runs"], strict=True
    ):
        settings = run["settings"]
        i = settings.index("--input-pauses")
        if settings[i + 1] not in ("within", "choose"):
            raise ValueError("requires a finite schedule")
        locations = list(map(int, settings[i + 2].split(",")))
        data = score(cases(run, source["engine"], obs, added), locations)
        print(
            run["seed"],
            run["arm"],
            *(data[k] for k in ("natural", "trained", "definition", "query", "seven", "ten")),
        )
        total.setdefault(run["arm"], Counter()).update(data)
    print("arm", *next(iter(total.values())))
    for arm, values in total.items():
        print(arm, *values.values())
    costs = [x["costs"] for x in extra_clocks["runs"]]
    print("cpu,KiB", sum(x["cpu_s"] for x in costs), max(x["peak_rss_kib"] for x in costs))
    return total


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("rhythm", type=Path)
    cli.add_argument("extra", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    a = cli.parse_args()
    base = r.read(a.archive)
    if a.root:
        if not a.binary or a.extra.exists():
            cli.error("specify --binary and a new archive")
        r.write(a.extra, t.measure(base, a.root, a.binary, a.jobs, extra))
    describe(base, r.read(a.rhythm), r.read(a.extra))
