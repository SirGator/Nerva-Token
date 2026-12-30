"""Follow the order of identical cues through neutral answers and causal state exchanges."""

import argparse
import math
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

import dialog_word_changing_rule as u
import dialog_word_population as pop
import dialog_word_rule_transfer as tx

s, w, r, paths = u.s, u.w, u.r, u.d.paths
# Primary order -> second cue requests the first letter, other order the second letter.
ORDERS = ((1, 0), (0, 1))
AGES = s.AGES
DIGITS = tuple(w.SYMBOLS.index(x) for x in "12")
N = len(w.SYMBOLS)


def timing(run):
    args = run["settings"]
    ticks, wait = int(args[5]), int(args[args.index("--response-wait") + 1])
    if ticks <= 0 or wait <= 0:
        raise ValueError("need a positive period and response pause")
    return ticks, wait


def prefix(words, order, wait):
    if len(words) < 3 or any(a != b for a, b in words):
        raise ValueError("requires at least three neutral tasks")
    first = str(order[0] + 1)
    body = [word + "?" + word[0] + "." for word in words]
    text = first + "".join(body[:3]) + str(order[1] + 1) + "".join(body[3:])
    pauses = ",".join(f"{5 * j + 4 + int(j >= 3)}:{wait}" for j in range(len(words)))
    return text.encode().hex(), pauses


def histories(seed):
    for kind, age, words, _, _ in u.cases(seed, AGES):
        if kind == "neutral":
            yield age, words


def positions(seed, ticks, wait):
    for age, names in dict.fromkeys((a, words[:-1]) for a, words in histories(seed)):
        for policy in u.POLICIES:
            text, gaps = prefix(names, policy, wait)
            yield (
                (age, names, policy),
                (5 * len(names) + 2) * ticks + len(names) * wait,
                f"{text}\t{gaps}\t0\n",
            )


def exchanges(seed, ticks, wait):
    for age, words in histories(seed):
        (a, ga), (b, gb) = (prefix(words[:-1], o, wait) for o in ORDERS)
        fields = (a, b, (words[-1] + "?").encode().hex(), str(wait), ga, gb)
        yield (age, words), len(words) * (5 * ticks + wait), "\t".join(fields) + "\n"


def stimulus(lines):
    return "".join(last for _, _, last in lines)


def form(run):
    return struct.Struct(f"<{int(run['curve'][-1]['neurons'])}f")


def measure(run, root, binary):
    seed = run["seed"]
    path = root / run["arm"] / str(seed) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("wrong endpoint")
    ticks, wait = timing(run)
    probe = list(positions(seed, ticks, wait))
    pairs = list(exchanges(seed, ticks, wait))

    def cell_values(lines):
        data = bytearray()
        fmt = form(run)
        width = fmt.size // 4 - 2 * N
        cells, ins, outs, core, _ = pop.read_graph(lines, N, width, None)
        indices = [
            cells[v] for v in [*(ins[i] for i in range(N)), *(outs[i] for i in range(N)), *core]
        ]
        for (_, clock, _), line in zip(probe, lines, strict=True):
            actual, *values = line.split()
            if int(actual) != clock or len(values) != len(indices):
                raise ValueError("unaligned population")
            data.extend(fmt.pack(*(float(values[i]) for i in indices)))
        return bytes(data)

    def winners(lines):
        data = bytearray()
        for ((_, clock, _), mask), line in zip(product(pairs, tx.MASKS), lines, strict=True):
            actual, index, *scores = line.split()
            if (int(actual), int(index), len(scores)) != (clock, mask, N):
                raise ValueError("unaligned mask")
            data.append(tx.paths.y.x.winner(tx.paths.y.x.finite(list(map(float, scores)))))
        return bytes(data)

    return {
        "seed": seed,
        "arm": run["arm"],
        "sha256": run["final"],
        "neurons": paths.replay([binary, "population", path], stimulus(probe), cell_values),
        "exchange": paths.replay([binary, "transfer", path], stimulus(pairs), winners),
    }


def study(source, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        result = list(pool.map(lambda v: measure(v, root, binary), source["runs"]))
    return {"engine": w.engines.digest(binary), "runs": result}


def distances(a, b):
    if any(not math.isfinite(v) for v in (*a, *b)) or len(a) < 2 * N + 1:
        raise ValueError("invalid cell activity")
    deltas = [abs(x - y) for x, y in zip(a, b, strict=True)]
    return {
        "cue": max(deltas[i] for i in DIGITS),
        "other": max(deltas[i] for i in range(N) if i not in DIGITS),
        "output": max(deltas[N : 2 * N]),
        "core": max(deltas[2 * N :]),
    }


def aligned(run, obs):
    if (run["seed"], run["arm"], run["final"]) != (obs["seed"], obs["arm"], obs["sha256"]):
        raise ValueError("mismatched graph")
    seed = run["seed"]
    ticks, wait = timing(run)
    probe = list(positions(seed, ticks, wait))
    pairs = list(exchanges(seed, ticks, wait))
    states = {}
    for ((age, names, p), _, _), z in zip(
        probe, paths.unpack(obs["neurons"], form(run), stimulus(probe)), strict=True
    ):
        states[age, names, p] = z
    # Substitution is causal only if both unmodified prefixes in the free
    # test generated exactly the history replayed by the measuring apparatus.
    free = {
        (age, words): entries
        for kind, age, words, _, entries in u.recover(run, run["changes"])
        if kind == "neutral"
    }
    answers = paths.unpack(obs["exchange"], tx.paths.WIN, stimulus(pairs))
    for ((age, words), _, _), values in zip(pairs, answers, strict=True):
        if max(values) >= N:
            raise ValueError("answer outside alphabet")
        seen = free[age, words]
        previous = [word[0] + "." for word in words[:-1]]
        covered = all(seen[o][:-1] == previous for o in ORDERS)
        ok = covered and all(seen[o][-1] == words[-1][o[1]] + "." for o in ORDERS)
        if covered and tuple(w.SYMBOLS[i] for i in (values[0], values[15])) != tuple(
            seen[o][-1][0] for o in ORDERS
        ):
            raise ValueError("intervention endpoint differs from intact continuation")
        c = Counter(seen=1, covered=int(covered), correct=int(ok))
        if ok:
            c.update(tx.judges(values, words[-1]))
            if not c["eligible"]:
                raise ValueError("answers unexpectedly reversed")
        z = {p: states[age, words[:-1], p] for p in u.POLICIES}
        delta = distances(*(z[o] for o in ORDERS))
        stay = distances(z[0, 0], z[1, 1])
        yield (age, words), c, delta, stay


def describe(source, audit):
    if len(audit["engine"]) != 64:
        raise ValueError("missing instrument")
    counts = {}
    costs = []
    measures = {}
    for v, a in zip(source["runs"], audit["runs"], strict=True):
        for (age, words), c, d, stay in aligned(v, a):
            key = (v["arm"], age)
            counts.setdefault(key, Counter()).update(c)
            measures.setdefault(key, {})[v["seed"], words[:-1]] = (d, stay)
        costs.extend(a[k]["costs"] for k in ("neurons", "exchange"))
    print(
        "model age covered correct input internal output rest mixed | median maximum order gaps: cue other output core stay-cue | exact-zero order gaps: cue core all"
    )
    for (arm, age), c in counts.items():
        vals = list(measures[arm, age].values())
        print(
            arm,
            age,
            *(c[k] for k in ("covered", "correct", *tx.paths.GROUPS, "mixed")),
            *(f"{median(d[k] for d, _ in vals):.5g}" for k in ("cue", "other", "output", "core")),
            f"{median(p['cue'] for _, p in vals):.5g}",
            *(sum(d[k] == 0 for d, _ in vals) for k in ("cue", "core")),
            sum(max(d.values()) == 0 for d, _ in vals),
        )
    print(
        "CPU-s and peak KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs)
    )
    return counts, measures


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    base = r.read(v.source or v.archive.with_name("changing-rule.json.gz"))
    if v.root:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, study(base, v.root, v.binary, v.jobs))
    describe(base, r.read(v.archive))
