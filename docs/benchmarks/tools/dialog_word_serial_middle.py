"""Inspect competition between the second and third letter in matched triples."""

import argparse
import math
import struct
from collections import Counter
from itertools import chain, product
from pathlib import Path
from statistics import median

import dialog_word_order_paths as paths
import dialog_word_serial as s

w = s.w
TIMES = (2, 3, 4, 5)
ROW = struct.Struct("<11f")
MASKS = tuple(range(16))


def pairs(seed):
    groups = s.panel(seed)
    for seen, part in ((True, groups["train"][21:]), (False, groups["novel"])):
        by = {}
        for q in chain.from_iterable(part):
            a, x, c = q.answer[:3]
            by.setdefault((a, c), []).append(x)
        if len(by) != 30:
            raise ValueError("unbalanced context")
        for (a, c), options in sorted(by.items()):
            x, y = sorted(options)
            if len({a, c, x, y}) != 4:
                raise ValueError("middle options must be distinct from both ends")
            yield seen, a, c, x, y


def requests(seed):
    lines = []
    for (_, a, c, x, y), k in product(pairs(seed), TIMES):
        # Both recordings are given the same first output. At k=5 only
        # the currently active output ports can affect the decision.
        left, right = (a + middle + c + "?" + a for middle in (x, y))
        if left[k:] != right[k:]:
            raise ValueError("different suffix")
        line = "\t".join(v.encode().hex() for v in (left[:k], right[:k], left[k:]))
        lines.append(line + "\t0\n")
    return "".join(lines)


def pack(lines):
    vals = bytearray()
    for line, (_, _, mask) in zip(lines, product(range(60), TIMES, MASKS), strict=True):
        t, m, *zs = line.split()
        if (int(t), int(m)) != (10, mask):
            raise ValueError("clock or cell mask changed")
        vals.extend(ROW.pack(*map(float, zs)))
    return bytes(vals)


def study(source, root, binary):
    out = []
    digest = w.engines.digest(binary)
    if source["engine"] != digest:
        raise ValueError("use the training engine")
    for run in source["runs"]:
        seed, arm = run["seed"], run["arm"]
        model = root / arm / str(seed) / "model.nvt"
        if w.engines.digest(model) != run["final"]:
            raise ValueError("changed graph")
        obs = paths.replay([binary, "transfer", model], requests(seed), pack)
        out.append(dict(arm=arm, seed=seed, sha256=run["final"], **obs))
    return {"engine": digest, "runs": out}


def neuron(z):
    if not all(map(math.isfinite, z)):
        raise ValueError("nonfinite output")
    return w.SYMBOLS[z.index(max(z))]


def margin(z, x, y):
    return z[w.SYMBOLS.index(x)] - z[w.SYMBOLS.index(y)]


def assess(run, record):
    a = run["seed"]
    if (record["arm"], record["seed"], record["sha256"]) != (run["arm"], a, run["final"]):
        raise ValueError("wrong checkpoint or graph")
    series = paths.unpack(record, ROW, requests(a))
    raw = w.decode(run["observations"][-1], s.b.questions(s.panel(a)))
    d = Counter()
    margins = {k: [] for k in ("free", "substitution")}
    for seen, first, last, x, y in pairs(a):
        baseline = None
        for k in TIMES:
            z = [next(series) for _ in MASKS]
            labels = list(map(neuron, z))
            if baseline is None:
                baseline = (z[0], z[15])
                wins = []
                for name, rival, v in ((x, y, z[0]), (y, x, z[15])):
                    reply = raw[first + name + last + "?"]
                    chosen = neuron(v)
                    if first == reply[0] and chosen != reply[1]:
                        raise ValueError("unmodified generation diverged")
                    rank = margin(v, name, rival) > 0
                    wins.append(rank)
                    d[seen, "true"] += chosen == name
                    d[seen, "last"] += chosen == last
                    d[seen, "rank"] += rank
                    if not seen and first == reply[0]:
                        d["free"] += 1
                        if chosen == last:
                            d["substitution"] += 1
                            d["substitution_rank"] += rank
                            d["second_rank"] += sum(u >= v[w.SYMBOLS.index(name)] for u in v) == 2
                            margins["substitution"].append(margin(v, name, last))
                        margins["free"].append(margin(v, name, last))
                d[seen, "both"] += all(wins)
                d[seen, "both_true"] += labels[0] == x and labels[15] == y
            if (z[0], z[15]) != baseline:
                raise ValueError("cut alone changed the state")
            for m in MASKS:
                followed = margin(z[m], y, x) > 0 and margin(z[15 - m], x, y) > 0
                d[seen, k, m, "rank"] += followed
                d[seen, k, m, "true"] += labels[m] == y and labels[15 - m] == x
                d[seen, k, m, "stable"] += followed and all(wins)
    if next(series, None) is not None:
        raise ValueError("excess observations")
    return d, margins


def report(source, trial):
    if source["engine"] != trial["engine"]:
        raise ValueError("changed inference engine")
    s.verify(source)
    agg = {k: Counter() for k in s.ARMS}
    values = {k: {"free": [], "substitution": []} for k in s.ARMS}
    costs = []
    for run, record in zip(source["runs"], trial["runs"], strict=True):
        d, m = assess(run, record)
        agg[run["arm"]].update(d)
        costs.append(record["costs"])
        for k, v in m.items():
            values[run["arm"]][k].extend(v)
    print("known? correct last ranked paired_correct paired_ranked")
    for arm, d in agg.items():
        for seen in (True, False):
            print(arm, seen, *(d[seen, k] for k in ("true", "last", "rank", "both_true", "both")))
        print(
            arm,
            *(d[k] for k in ("free", "substitution", "substitution_rank", "second_rank")),
            *(median(v) if v else None for v in values[arm].values()),
        )
        for k, key in product(TIMES, ("true", "stable")):
            print(arm, k, key, *(d[False, k, m, key] for m in MASKS))
    print(
        "processes",
        len(costs),
        sum(c["cpu_s"] for c in costs),
        sum(c["elapsed_s"] for c in costs),
        max(c["peak_rss_kib"] for c in costs),
    )
    return agg


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dialog-words" / "serial.json.gz",
    )
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    base = s.r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        s.r.write(args.archive, study(base, args.root, args.binary))
    report(base, s.r.read(args.archive))
