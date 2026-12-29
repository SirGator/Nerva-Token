"""Separate timing of the first pulse from word-internal hesitation."""

import argparse
from collections import Counter
from pathlib import Path

import dialog_word_rhythm as rhythm

r = rhythm.r
DELAYS = (1, 2, 3, 4, 8, 16, 32, 64)


def before(row):
    _, _, text, at, _ = row
    yield "natural", text, 0, ""
    for gap in DELAYS:
        yield f"quiet-{gap}", "", gap, text
    for where in (3, at, at + 2, at + 4, at + 6):
        yield f"gap-{where}", text[:where], 1, text[where:]


def stable(rows, schedules):
    """Both answers to the same question must survive every schedule."""
    if len(rows) % 4 or not schedules:
        raise ValueError("incomplete comparisons")
    correct = [all(row[k][1] for k in schedules) for row in rows]
    pairs = [correct[i] and correct[i + 2] for i in range(len(rows)) if i % 4 < 2]
    return sum(pairs), sum(a and b for a, b in zip(pairs[::2], pairs[1::2], strict=True))


def describe(source, archive, timing=None):
    if len(archive["engine"]) != 64 or not source["runs"]:
        raise ValueError("missing probe binary or source")
    controls = timing["runs"] if timing else [None] * len(source["runs"])
    totals = {}
    for run, obs, control in zip(source["runs"], archive["runs"], controls, strict=True):
        arm = run["arm"]
        rows = rhythm.grid(run, obs, source["engine"], before)
        if control is not None:
            ref = rhythm.grid(run, control, source["engine"])
            for measured, initial in zip(rows, ref, strict=True):
                for a, b in (
                    ("natural", "natural"),
                    ("gap-6", "definition-before"),
                    ("gap-8", "definition-inside"),
                    ("gap-10", "definition-after"),
                ):
                    if measured[a] != initial[b]:
                        raise ValueError("unmatched repeat of timing experiment")
        counts = totals.setdefault(arm, Counter())
        print(arm, run["seed"], end=" ")
        for name in rows[0]:
            solved = 0
            for i, row in enumerate(rows):
                counts[name, "ok"] += row[name][1]
                counts[name, "same-prediction"] += row[name][0] == row["natural"][0]
                counts[name, "same-before"] += row[name][0] == row["gap-6"][0]
                if i % 4 < 2:
                    pair = (row, rows[i + 2])
                    ok = all(u[name][1] for u in pair)
                    solved += ok
                    counts[name, "pair"] += ok
                    counts[name, "kept"] += ok and all(u["natural"][1] for u in pair)
                if i % 4 == 0:
                    counts[name, "square"] += all(u[name][1] for u in rows[i : i + 4])
            print(solved, end=" ")
        print()
        for delays in ((1, 2, 4), (1, 2, 3, 4, 8), DELAYS):
            keys = ("natural", *(f"quiet-{d}" for d in delays))
            a, b = stable(rows, keys)
            last = delays[-1]
            counts[last, "stable-pairs"] += a
            counts[last, "stable-squares"] += b
            counts[last, "starts"] += int(a > 0)
    print("arm schedule correct pair square kept same-prediction same-before")
    for arm, counts in totals.items():
        for name in rows[0]:
            print(
                arm,
                name,
                *(
                    counts[name, k]
                    for k in ("ok", "pair", "square", "kept", "same-prediction", "same-before")
                ),
            )
    print("arm stable-through pairs squares positive-starts")
    for arm, counts in totals.items():
        for last in (4, 8, 64):
            print(
                arm, last, *(counts[last, k] for k in ("stable-pairs", "stable-squares", "starts"))
            )
    print(
        "cpu_s elapsed_s peak_rss_kib",
        *(
            op(row["costs"][k] for row in archive["runs"])
            for op, k in ((sum, "cpu_s"), (sum, "elapsed_s"), (max, "peak_rss_kib"))
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--rhythm", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    base = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, rhythm.measure(base, args.root, args.binary, args.jobs, before))
    describe(base, r.read(args.archive), r.read(args.rhythm) if args.rhythm else None)
