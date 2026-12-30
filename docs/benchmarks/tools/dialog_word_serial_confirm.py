"""Out-of-sample replication of timing effects on spelling in a direct neural graph."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_word_serial_clock as t

SEEDS = range(17041, 17061)
ARMS = tuple("mixed-" + c for c in t.CLOCKS)


def verify(data):
    if data["version"] != 1:
        raise ValueError("unknown timing archive")
    seen = {}
    out = {c: [] for c in t.CLOCKS}
    for (seed, a), run in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        clock = t.ARMS[a][1]
        pair = seen.setdefault(seed, (run["train"], run["plan"]))
        if (run["train"], run["plan"]) != pair:
            raise ValueError("training examples changed between schedules")
        out[clock].append(t.review(data, run, a, seed))
    return out


def complete(runs):
    return [s[-1]["novel"]["complete"] for s in runs]


def contrast(x, y):
    changes = [a - b for a, b in zip(x, y, strict=True)]
    return sum(changes), sum(d > 0 for d in changes), changes.count(0), sum(d < 0 for d in changes)


def advantage(x, y):
    gain, wins, _, _ = contrast(x, y)
    return gain >= 30 and wins >= 14


def passes(n, control, seen, errors):
    return (
        len(n) == 20
        and sum(n) >= 140
        and sum(k >= 7 for k in n) >= 14
        and advantage(n, control)
        and all(a >= b for a, b in zip(seen, (114, 570, 1140), strict=True))
        and errors <= 116
    )


def shape(prompt, output):
    """Describe order and repetition without tying a role to a specific port."""
    ports = dict(zip(dict.fromkeys(prompt[:-1]), "ABCD", strict=False))
    body, end, _ = output.partition(".")
    return "".join(ports.get(k, "x") for k in body) + (end or "!")


def probe_errors(data):
    out = {}
    for run in data["runs"]:
        mode, clock = t.ARMS[run["arm"]]
        if mode != "mixed":
            raise ValueError("unexpected repeated examples in training")
        g = t.h.partitions(run["seed"])
        y = t.w.decode(run["observations"][-1], t.b.questions(t.h.pool(g)))
        for k in ("front", "outer", "back", "same", "longer"):
            out.setdefault((clock, k), Counter()).update(
                shape(q.prompt, y[q.prompt]) for group in g[k] for q in group
            )
    return out


def report(data):
    series = verify(data)
    scores = {c: complete(runs) for c, runs in series.items()}
    for c, runs in series.items():
        counts = {k: t.b.aggregate(runs, k) for k in runs[0][-1]}
        j = counts["novel"]
        print(
            "learning", c, *(t.b.aggregate(runs, "novel", i)["complete"] for i in range(t.s.EPOCHS))
        )
        print(
            "known & probes",
            c,
            *[
                counts[k]["exact"]
                for k in ("single", "pair", "triple", "front", "outer", "back", "same", "longer")
            ],
        )
        print(
            "novel",
            c,
            j["exact"],
            j["ended"],
            j["items"],
            *(j["position", i] for i in range(3)),
            j["second_from_last"],
        )
        n = scores[c]
        print("graphs", c, sum(k >= 7 for k in n), n)
        if c == "input":
            known = [counts[k]["exact"] for k in ("single", "pair", "triple")]
            print(
                "decision",
                passes(n, scores["held"], known, j["second_from_last"]),
                advantage(n, scores["fast"]),
            )
    for c in ("held", "fast", "output", "pulse"):
        print("input vs", c, *contrast(scores["input"], scores[c]))
    for (clock, key), counts in probe_errors(data).items():
        print(
            "probe",
            clock,
            key,
            counts.most_common(5),
            "ended at 4",
            sum(n for y, n in counts.items() if len(y) == 5 and y.endswith(".")),
        )
    t.w.costs(data["runs"])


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
        t.r.write(args.archive, t.train(args.train, args.binary, args.jobs, seeds=SEEDS, arms=ARMS))
    report(t.r.read(args.archive))
