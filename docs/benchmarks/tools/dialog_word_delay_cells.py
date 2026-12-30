"""Trace sign changes in the history by query interaction under matched duration."""

import argparse
import math
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_delay_scores as x
import dialog_word_population as pop

d, w, p, r = x.d, x.w, x.p, x.r
P = len(w.SYMBOLS)
CELLS = struct.Struct("<54f")
LOCATIONS = (0, 2, 3)
LENGTHS = (1, 2, 3)
STEPS = (3, 4, 5, 6, 7)
CUTS = (3, 4, 5)
MASKS = range(16)


def pairs(seed):
    for group in d.e.panel(seed)["novel"]:
        name = group[0].prompt[:2]
        if name < name[::-1]:
            yield name


def prompts(name):
    return [a + "?" + b for a, b in product((name, name[::-1]), repeat=2)]


def sweep(seed, mode):
    if mode == "population":
        yield from product(pairs(seed), LENGTHS, LOCATIONS, STEPS)
    elif mode == "transfer":
        yield from product(pairs(seed), LENGTHS, LOCATIONS[1:], CUTS)
    else:
        raise ValueError(mode)


def requests(seed, mode):
    for name, n, at, t in sweep(seed, mode):
        for prompt in prompts(name):
            pre = prompt[:t].encode().hex()
            if mode == "population":
                yield f"{pre}\t{at}:{n}\t{max(t - 5, 0)}\n"
            else:
                tail = prompt[t:].encode().hex()
                yield f"{pre}\t{pre}\t{tail}\t2\t0:{n}\t{at}:{n}\n"


def finite(v, width):
    if len(v) != width or not all(map(math.isfinite, v)):
        raise ValueError("invalid signal")
    return v


def encode(stream, seed, mode, graph):
    body = bytearray()
    steps = sweep(seed, mode)
    if mode == "population":
        cells, inputs, outputs, core, _ = pop.read_graph(stream, P, 32, 264)
        order = [inputs[i] for i in range(P)] + core + [outputs[i] for i in range(P)]
        graph.extend(order)
        for ((_, n, _, step), _), line in zip(product(steps, range(4)), stream, strict=True):
            tick, *values = line.split()
            if int(tick) != step + n:
                raise ValueError("bad population clock")
            v = finite(list(map(float, values)), 54)
            body.extend(CELLS.pack(*(v[cells[i]] for i in order)))
    else:
        for ((_, n, _, _), _, k), line in zip(product(steps, range(4), MASKS), stream, strict=True):
            tick, mask, *values = line.split()
            if (int(tick), int(mask)) != (7 + n, k):
                raise ValueError("misaligned branch")
            body.extend(x.SCORES.pack(*x.finite(list(map(float, values)))))
    return bytes(body)


def replay(run, root, binary):
    seed = run["seed"]
    path = root / run["arm"] / str(seed) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("wrong checkpoint")
    graph = []

    def probe(mode):
        return p.replay(
            [binary, mode, path],
            "".join(requests(seed, mode)),
            lambda stream: encode(stream, seed, mode, graph),
        )

    return {
        "seed": seed,
        "arm": run["arm"],
        "sha256": run["final"],
        "population": probe("population"),
        "transfer": probe("transfer"),
        "ids": graph,
    }


def measure(source, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        trials = [pool.submit(replay, v, root, binary) for v in source["runs"]]
        return {"engine": w.engines.digest(binary), "runs": [f.result() for f in trials]}


def values(v):
    return [s[x.A] - s[x.B] for s in v]


def ordered(s):
    a, b, c, e = s
    return min(a, e) > max(b, c)


def reversed_order(s):
    a, b, c, e = s
    return max(a, e) < min(b, c)


def effect(s):
    a, b, c, e = s
    return ((a - b) - (c - e)) / 4


def mixed(matrix):
    return [effect(y) for y in zip(*matrix, strict=True)]


def alignment(g, h):
    return sum(a * b for a, b in zip(g, h, strict=True))


def scores(seed, obs):
    rows = list(x.requests(d.e.panel(seed)["novel"]))
    records = p.unpack(obs, x.SCORES, "".join(q[-1] for q in rows))
    return {(n, at, q.prompt): x.finite(v) for (n, at, q, _), v in zip(rows, records, strict=True)}


def decode(seed, run, sample, previous):
    identity = (seed, "A", run["final"])
    if (
        (run["seed"], run["arm"]) != identity[:2]
        or any((v["seed"], v["arm"], v["sha256"]) != identity for v in (sample, previous))
        or len(sample["ids"]) != 54
        or len(set(sample["ids"])) != 54
    ):
        raise ValueError("wrong checkpoint or neuron identities")
    baseline = scores(seed, previous)
    popdata = p.unpack(sample["population"], CELLS, "".join(requests(seed, "population")))
    by = {}
    for key in sweep(seed, "population"):
        name, n, at, t = key
        rows = [finite(next(popdata), 54) for _ in range(4)]
        if t == 3 and (rows[0] != rows[1] or rows[2] != rows[3]):
            raise ValueError("query affected a state before its arrival")
        if t == 7:
            for q, v in zip(prompts(name), rows, strict=True):
                z = baseline[n, at, q]
                out = v[-P:]
                if x.winner(z) != x.winner(out):
                    raise ValueError("incorrect output observation")
                j = max(range(P), key=lambda j: abs(out[j]))
                if (
                    out[j] == 0
                    or z[j] / out[j] <= 0
                    or any(
                        not math.isclose(zk, ok * z[j] / out[j], abs_tol=1e-5, rel_tol=1e-6)
                        for ok, zk in zip(out, z, strict=True)
                    )
                ):
                    raise ValueError("output activities do not match independently recorded logits")
        by[key] = mixed(rows)
    if next(popdata, None) is not None:
        raise ValueError("trailing cell data")
    control = p.unpack(sample["transfer"], x.SCORES, "".join(requests(seed, "transfer")))
    changes = {}
    for key in sweep(seed, "transfer"):
        name, n, at, _ = key
        rows = [[x.finite(next(control)) for _ in MASKS] for _ in range(4)]
        for q, row in zip(prompts(name), rows, strict=True):
            if row[0] != baseline[n, 0, q] or row[15] != baseline[n, at, q]:
                raise ValueError("endpoint differs from unmodified timed decision")
        changes[key] = [values(col) for col in zip(*rows, strict=True)]
    if next(control, None) is not None:
        raise ValueError("trailing controls")
    return by, changes


def analyze(source, archive, prior):
    if len(archive["engine"]) != 64:
        raise ValueError("missing probe identity")
    cells = {}
    shifts = {}
    for seed, run, y, raw in zip(
        d.check.SEEDS, source["runs"], archive["runs"], prior["runs"], strict=True
    ):
        by, changes = decode(seed, run, y, raw)
        for key, m in by.items():
            name, n, at, t = key
            early = by[name, n, 0, t]
            if at == 0:
                continue
            c = cells.setdefault((n, at, t), Counter())
            for group, sl in [
                ("in", slice(0, P)),
                ("core", slice(P, -P)),
                ("out", slice(-P, None)),
            ]:
                a, b = early[sl], m[sl]
                c[group + "-active"] += max(map(abs, b)) > 1.0e-6
                c[group + "-same"] += a == b
                c[group + "-reverse"] += alignment(a, b) < 0
            c["negative"] += m[-P + x.A] < m[-P + x.B]
            c["positive"] += m[-P + x.A] > m[-P + x.B]
        for (_, n, at, t), v in changes.items():
            c = shifts.setdefault((n, at, t), Counter())
            c["aligned"] += ordered(v[0])
            c["opposite"] += reversed_order(v[15])
            if not (ordered(v[0]) and reversed_order(v[15])):
                continue
            c["both"] += 1
            for mask in MASKS:
                c[mask, "positive"] += ordered(v[mask])
                c[mask, "negative"] += reversed_order(v[mask])
                c[mask, "switch"] += reversed_order(v[mask]) and ordered(v[15 - mask])
            for i, bit in enumerate((1, 2, 4, 8)):
                c[i, "exact"] += all(
                    reversed_order(v[k]) if bit & k else ordered(v[k]) for k in MASKS
                )
    print("ticks gap_at t in/core/out[active same reverse] output+ output-")
    for key, c in sorted(cells.items()):
        print(
            *key,
            *(c[g + "-" + f] for g in ("in", "core", "out") for f in ("active", "same", "reverse")),
            c["positive"],
            c["negative"],
        )
    print(
        "ticks gap_at cut aligned opposite both switch[1 2 4 8] strict[1 2 4 8] restores[1 2 4 8]"
    )
    for key, c in sorted(shifts.items()):
        print(
            *key,
            c["aligned"],
            c["opposite"],
            c["both"],
            *(c[k, "switch"] for k in (1, 2, 4, 8)),
            *(c[i, "exact"] for i in range(4)),
            *(c[15 - k, "positive"] for k in (1, 2, 4, 8)),
        )
    for mode in ("population", "transfer"):
        costs = [y[mode]["costs"] for y in archive["runs"]]
        print(
            mode,
            "rows cpu,KiB",
            len(costs)
            * len(list(requests(d.check.SEEDS[0], mode)))
            * (16 if mode == "transfer" else 1),
            sum(v["cpu_s"] for v in costs),
            max(v["peak_rss_kib"] for v in costs),
        )
    return cells, shifts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    a = cli.parse_args()
    base = d.old(r.read(a.archive.with_name("order-check.json.gz")))
    if a.root:
        if not a.binary or a.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(a.archive, measure(base, a.root, a.binary, a.jobs))
    analyze(base, r.read(a.archive), r.read(a.archive.with_name("delay-scores.json.gz")))
