"""Read the three-way interaction of verb, rank and letter order from the 50 output cells."""

import argparse
import math
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

import dialog_word_rule_german as x

r, w, paths = x.r, x.w, x.u.d.paths
BITS = tuple(product(range(2), repeat=3))
SCHEMA = struct.Struct("<50f")


def requests(run):
    examples = x.fresh(run["seed"])
    code = x.lex.Code(x.ALPHABET, x.MERGES, examples["train"][0])
    if code.vocab != run["vocab"] or len(code.vocab) != 50:
        raise ValueError("unexpected ports")
    qs = x.u.b.questions(examples)
    rows = "".join(f"\t0\tintact\t{q.prompt.encode().hex()}\n" for q in qs)
    return code, qs, rows


def finite(values):
    if len(values) != 50 or not all(map(math.isfinite, values)):
        raise ValueError("invalid output cell activity")
    return values


def measure(run, root, binary):
    code, qs, rows = requests(run)
    base = root / run["arm"] / str(run["seed"])
    ticks = int(run["settings"][5])

    def pack(stream):
        data = bytearray()
        for q, line in zip(qs, stream, strict=True):
            actual, *v = line.split()
            if int(actual) != len(code.encode(q.prompt)) * ticks + x.WAIT:
                raise ValueError("wrong clock")
            data.extend(SCHEMA.pack(*finite(list(map(float, v)))))
        return bytes(data)

    observations = []
    for i, obs in enumerate(run["observations"], 1):
        m = base / f"{i}.nvt"
        if w.engines.digest(m) != obs["sha256"]:
            raise ValueError("wrong frozen stage")
        replay = paths.replay([binary, "timeline", m, "--response-wait", str(x.WAIT)], rows, pack)
        observations.append(dict(sha256=obs["sha256"], **replay))
    return {"seed": run["seed"], "arm": run["arm"], "observations": observations}


def frozen(source, root, binary, jobs):
    digest = w.engines.digest(binary)
    if source["engine"] != digest:
        raise ValueError("expected the original engine")
    with ThreadPoolExecutor(jobs) as pool:
        trials = [pool.submit(measure, v, root, binary) for v in source["runs"]]
        return {"engine": digest, "runs": [f.result() for f in trials]}


def sign(bits):
    return 1 - 2 * (sum(bits) % 2)


def margins(gap):
    if set(gap) != set(BITS) or not all(map(math.isfinite, gap.values())):
        raise ValueError("incomplete factorial design")
    signed = [sign(k) * gap[k] for k in BITS]
    return math.fsum(signed) / 8, min(signed)


def winner(v):
    return max(range(len(v)), key=lambda i: (v[i], i))


def cube(word, code, outputs, replies):
    """Fixed identity gap, positive on give-first-AB. Do not mask any competing port."""
    a, b = word
    if a >= b:
        raise ValueError("use the ordered representative of each unordered pair")
    first, second = code.index[a], code.index[b]
    gaps, ids = {}, {}
    full = True
    for v, k, j in BITS:
        q = x.ask(word[::-1] if j else word, v ^ k, (v, k))
        if q.answer != (b if v ^ k ^ j else a) + ".":
            raise ValueError("sign differs from the requested token")
        data = finite(outputs[q.prompt])
        gaps[v, k, j] = data[first] - data[second]
        ids[v, k, j] = winner(data)
        full &= replies[q.prompt] == q.answer
    effect, minimum = margins(gaps)
    count = Counter()
    count["positive"] = effect > 0
    count["binary"] = minimum > 0
    count["strict"] = all(ids[bits] == (first if sign(bits) > 0 else second) for bits in BITS)
    count["full"] = full
    count["outside"] = sum(y not in (first, second) for y in ids.values())
    for i, axis in enumerate(("verb", "rank", "order")):
        for bits in BITS:
            if bits[i]:
                continue
            other = bits[:i] + (1,) + bits[i + 1 :]
            count[axis, "same"] += ids[bits] == ids[other]
            goal = first if sign(bits) > 0 else second
            count[axis, "both"] += ids[bits] == goal and ids[other] == first + second - goal
    return count, effect, minimum


def extract(run, raw, engine):
    code, qs, rows = requests(run)
    if (
        (run["seed"], run["arm"]) != (raw["seed"], raw["arm"])
        or len(run["observations"]) != x.EPOCHS
        or run["observations"][-1]["sha256"] != run["final"]
    ):
        raise ValueError("mismatched graph")
    for j, (obs, probe) in enumerate(zip(run["observations"], raw["observations"], strict=True), 1):
        if obs["sha256"] != probe["sha256"]:
            raise ValueError("mismatched stage")
        replies = x.lex.decode(obs, code, qs, engine, x.WAIT)
        values = {}
        for q, v, actual in zip(qs, paths.unpack(probe, SCHEMA, rows), obs["ids"], strict=True):
            if winner(finite(v)) != actual[0]:
                raise ValueError("winner disagrees with unmasked free generation")
            values[q.prompt] = v
        for split, pairs in (("train", r.BALANCED), ("novel", r.HELD)):
            words = set(x.s.n.names(run["seed"], pairs))
            if words != {t[::-1] for t in words} or any(a == b for a, b in words):
                raise ValueError("missing reversed trials")
            for word in sorted(words):
                if word[0] < word[1]:
                    yield j, split, cube(word, code, values, replies)


def describe(source, archive):
    if source["engine"] != archive["engine"]:
        raise ValueError("changed engine")
    by = {}
    costs = []
    seen = set()
    for run, raw in zip(source["runs"], archive["runs"], strict=True):
        key = run["arm"], run["seed"]
        if key in seen:
            raise ValueError("duplicate graph")
        seen.add(key)
        for j, split, result in extract(run, raw, source["engine"]):
            by.setdefault((run["arm"], split, j), []).append(result)
        costs.extend(v["costs"] for v in raw["observations"])
    print(
        "arm split epoch cubes median-effect median-min positive binary first full outside | same winner verb rank order | both correct verb rank order"
    )
    for (name, split, j), items in sorted(by.items()):
        c = Counter()
        for a, _, _ in items:
            c.update(a)
        print(
            name,
            split,
            j,
            len(items),
            round(median(t[1] for t in items), 5),
            round(median(t[2] for t in items), 5),
            *(c[k] for k in ("positive", "binary", "strict", "full", "outside")),
            *(c[k, metric] for metric in ("same", "both") for k in ("verb", "rank", "order")),
        )
    print(
        "CPU-s and peak KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", default=2, type=int)
    v = cli.parse_args()
    base = r.read(v.source or v.archive.with_name("rule-german.json.gz"))
    if v.root:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, frozen(base, v.root, v.binary, v.jobs))
    describe(base, r.read(v.archive))
