"""Which local states carry a change of spelling order through a silent gap?"""

import argparse
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_delay_cells as y
import dialog_word_delay_full as x

d, o, w, r = x.d, x.o, x.w, x.r
WIN = struct.Struct("<16B")
DURATIONS = (0, 8, 22, 32, 64, 96, 128)
CUTS = (2, 3, 4, 5)
GROUPS = ("input", "internal", "output", "rest")


def trials(seed):
    for a, n, t in product(y.pairs(seed), DURATIONS, CUTS):
        for q in (a, a[::-1]):
            u = a + "?" + q
            v = a[::-1] + "?" + q
            fields = [s.encode().hex() for s in (u[:t], v[:t], u[t:])] + ["2"]
            if n:
                fields.extend([f"2:{n}"] * 2)
            yield (a, n, t), u, v, "\t".join(fields) + "\n"


def measure(run, root, binary):
    seed = run["seed"]
    path = root / run["arm"] / str(seed) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("unmatched checkpoint")
    panel = list(trials(seed))

    def pack(stream):
        data = bytearray()
        for (((_, n, _), _, _, _), mask), line in zip(product(panel, y.MASKS), stream, strict=True):
            tick, part, *scores = line.split()
            if (int(tick), int(part)) != (n + 7, mask):
                raise ValueError("misaligned branch")
            data.append(y.x.winner(y.x.finite(list(map(float, scores)))))
        return bytes(data)

    outcome = d.paths.replay([binary, "transfer", path], "".join(q[-1] for q in panel), pack)
    return dict(seed=seed, arm=run["arm"], sha256=run["final"], **outcome)


def grouped(source, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(measure, v, root, binary) for v in source["runs"]]
        return {"engine": w.engines.digest(binary), "runs": [f.result() for f in fs]}


def classify(pair):
    if len(pair) != 2 or any(len(row) != 16 for row in pair):
        raise ValueError("incomplete exchange")
    target = ((y.x.A, y.x.B), (y.x.B, y.x.A))
    winners = [(v[0], v[15]) for v in pair]
    if winners != list(target):
        return Counter()
    c = Counter(eligible=1)
    for bit, label in enumerate(GROUPS):
        flag = 1 << bit
        alone = all(row[flag] == row[15] and row[15 ^ flag] == row[0] for row in pair)
        strict = all(
            pred == row[15 if mask & flag else 0] for row in pair for mask, pred in enumerate(row)
        )
        c[label] = int(strict)
        c[label + "-alone"] = int(alone)
    c["mixed"] = int(not any(c[label] for label in GROUPS))
    return c


def scores(run, obs):
    seed = run["seed"]
    if (seed, run["arm"], run["final"]) != (obs["seed"], obs["arm"], obs["sha256"]):
        raise ValueError("different source")
    cases = list(o.requests(d.e.panel(seed)["novel"], (0,), x.TIMES))
    vals = d.paths.unpack(run["grid"], d.PAIR, "".join(k[-1] for k in cases))
    baseline = {(n, q.prompt): ids for (_, n, q, _), ids in zip(cases, vals, strict=True)}
    panel = list(trials(seed))
    rows = d.paths.unpack(obs, WIN, "".join(row[-1] for row in panel))
    groups = {}
    complete = {}
    for (key, u, v, _), pred in zip(panel, rows, strict=True):
        _, n, _ = key
        ends = baseline[n, u], baseline[n, v]
        if (pred[0], pred[-1]) != tuple(ids[0] for ids in ends) or max(pred) >= len(w.SYMBOLS):
            raise ValueError("diverged from free answers")
        groups.setdefault(key, []).append(pred)
        complete[key] = complete.get(key, True) and all(ids[1] == y.x.DOT for ids in ends)
    for key, pair in groups.items():
        c = classify(pair)
        c["with-dots"] = int(c["eligible"] and complete[key])
        yield key, c


def describe(source, audit):
    if len(audit["engine"]) != 64:
        raise ValueError("no diagnostic binary")
    groups = {}
    costs = []
    shifted = Counter()
    for (s, k), run, obs in zip(
        product(x.SEEDS, x.ARMS), source["runs"], audit["runs"], strict=True
    ):
        if (s, k) != (run["seed"], run["arm"]):
            raise ValueError("unmatched graph")
        per_pair = dict(scores(run, obs))
        for (a, n, t), c in per_pair.items():
            groups.setdefault((k, n, t), Counter()).update(c)
            if t == 2:
                shifted[k, n] += int(c["input"] and per_pair[a, n, 5]["internal"])
        costs.append(obs["costs"])
    print(
        "arm ticks cut eligible with-dots input internal output rest mixed switch-input switch-internal"
    )
    for (k, n), count in sorted(shifted.items()):
        print("shift", k, n, count)
    for (k, n, t), c in sorted(groups.items()):
        print(
            k,
            n,
            t,
            *(
                c[l]
                for l in (
                    "eligible",
                    "with-dots",
                    *GROUPS,
                    "mixed",
                    "input-alone",
                    "internal-alone",
                )
            ),
        )
    print(
        "seconds CPU KiB",
        sum(a["elapsed_s"] for a in costs),
        sum(a["cpu_s"] for a in costs),
        max(a["peak_rss_kib"] for a in costs),
    )
    return groups


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    base = r.read(v.archive.with_name("delay-full.json.gz"))
    if v.root:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, grouped(base, v.root, v.binary, v.jobs))
    describe(base, r.read(v.archive))
