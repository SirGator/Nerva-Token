"""Follow the effects of three changes to one spoken name with an identical subsequent question."""

import argparse
import base64
import math
import struct
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path
from statistics import median

import dialog_word_syllables as m

h, z, w, r, t = m.h, m.z, m.w, m.r, m.t
D = struct.Struct("<4f")
# Animal answer, absent answer, competitor, competitor ID
L = struct.Struct("<fffB")
MODES = ("same", "front", "end", "change")
CUTS = ("intact", "traces", "cells", "empty")
STAGES = ("name", "sentence", "request", "decision")


def alternatives(a, names):
    front = (a[2:4] + a[:2].lower() + a[4:]).capitalize()
    end = a[:2] + a[4:] + a[2:4]
    change = next(b for b in names if b[:4] == a[:4] and b != a)
    if not {a, front, end, change}.issubset(names):
        raise ValueError("unmatched name set")
    return a, front, end, change


def known(seed):
    train, _ = m.words(seed)
    return [h.hint(b, a, i) for a, i in product(train, z.CATEGORY) for b in alternatives(a, train)]


def counterfactuals(seed):
    _, test = m.words(seed)
    for a, i in product(test, z.CATEGORY):
        for kind, b in zip(MODES, alternatives(a, test), strict=True):
            yield a, i, b, kind


def distances(seed, wait):
    for a, i, b, kind in counterfactuals(seed):
        if kind == "same":
            continue
        for stage in STAGES:

            def view(name, stage=stage, i=i, a=a):
                if stage == "name":
                    return "Ein " + name
                if stage == "sentence":
                    return z.introduce(name, i)
                if stage == "request":
                    return z.introduce(name, i) + z.QUERY["value"]
                return h.hint(name, a, i).prompt

            yield kind, stage, view(a), view(b), wait if stage == "decision" else 0


def cuts(seed):
    for a, i, b, kind in counterfactuals(seed):
        for cut in CUTS:
            yield kind, cut, i, z.introduce(b, i), z.ask("value", a)


def replay(command, requests, pack):
    with tempfile.TemporaryFile("w+t") as src, tempfile.TemporaryFile("w+t") as dst:
        src.write(requests)
        src.seek(0)
        start = time.monotonic()
        with subprocess.Popen(command, stdin=src, stdout=dst) as proc:
            stats = w.engines.finish(proc, start)
        dst.seek(0)
        records = pack(dst)
    return {
        "inputs": w.sha(requests),
        "records": base64.b64encode(records).decode("ascii"),
        "costs": stats,
    }


def inputs(seed, wait):
    return "".join(
        f"{a.encode().hex()}\t{b.encode().hex()}\t{n}\n" for _, _, a, b, n in distances(seed, wait)
    )


def timelines(seed):
    return "".join(
        f"{a.encode().hex()}\t0\t{cut}\t{b.encode().hex()}\n" for _, cut, _, a, b in cuts(seed)
    )


def pack_d(lines, seed, wait, ticks, code, sizes):
    out = []
    for (_, _, a, b, n), line in zip(distances(seed, wait), lines, strict=True):
        step, *d = line.split()
        values = list(map(float, d[1::2]))
        if (
            len(code.encode(a)) != len(code.encode(b))
            or int(step) != ticks * len(code.encode(a)) + n
            or list(map(int, d[::2])) != sizes
            or any(not math.isfinite(x) or x < 0 for x in values)
        ):
            raise ValueError("bad trajectory")
        out.append(D.pack(*values))
    return b"".join(out)


def pack_l(lines, seed, wait, ticks, code):
    out = []
    for (_, _, animal, a, b), line in zip(cuts(seed), lines, strict=True):
        step, *v = line.split()
        values = list(map(float, v))
        if (
            code.encode(a) + code.encode(b) != code.encode(a + b)
            or int(step) != ticks * len(code.encode(a + b)) + wait
            or len(values) != len(code.vocab)
            or not all(map(math.isfinite, values))
        ):
            raise ValueError("bad decision")
        i, j = (code.index[k[0]] for k in (z.CATEGORY[animal], z.UNKNOWN))
        other = max(
            (k for k in range(len(values)) if k not in (i, j)), key=lambda k: (values[k], k)
        )
        out.append(L.pack(values[i], values[j], values[other], other))
    return b"".join(out)


def settings(run):
    seed = run["seed"]
    train, _ = m.words(seed)
    code = t.Code(z.ALPHABET, m.n.MERGES, {h.hint(a, a, i) for a in train for i in z.CATEGORY})
    if code.vocab != run["vocab"]:
        raise ValueError("changed ports")
    ticks = int(run["settings"][5])
    wait = (
        int(run["settings"][run["settings"].index("--response-wait") + 1])
        if "--response-wait" in run["settings"]
        else 0
    )
    return seed, ticks, wait, code


def measure(binary, root, run):
    seed, ticks, wait, code = settings(run)
    file = root / run["arm"] / str(seed) / "model.nvt"
    if w.engines.digest(file) != run["final"]:
        raise ValueError("changed checkpoint")
    ports = len(code.vocab)
    curve = run["curve"][-1]
    sizes = [ports, int(curve["neurons"]) - 2 * ports, ports, int(curve["edges"])]
    seen = t.predict(binary, file, known(seed), code, wait)
    ds = replay(
        [binary, "separation", file],
        inputs(seed, wait),
        lambda lines: pack_d(lines, seed, wait, ticks, code, sizes),
    )
    ls = replay(
        [binary, "timeline", file, "--response-wait", str(wait)],
        timelines(seed),
        lambda lines: pack_l(lines, seed, wait, ticks, code),
    )
    return {"seed": seed, "arm": run["arm"], "seen": seen, "distances": ds, "scores": ls}


def probe(root, binary, data, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(measure, binary, root, run) for run in data["runs"]]
        return {"engine": w.engines.digest(binary), "runs": [a.result() for a in futures]}


def unpack(record, fmt, expected):
    if (
        record["inputs"] != w.sha(expected)
        or min(record["costs"][k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
    ):
        raise ValueError("unmatched intervention or missing costs")
    return fmt.iter_unpack(base64.b64decode(record["records"], validate=True))


def metrics(qs, y):
    # Same matching, front swap, suffix swap, and last syllable change.
    result = Counter()
    for j, q in enumerate(qs):
        mode = MODES[j % 4]
        result[mode] += q.answer == y[q.prompt]
        if mode == "same":
            matched = q.answer == y[q.prompt]
        else:
            result["both-" + mode] += matched and q.answer == y[q.prompt]
    return result


def analyze(run, obs, engine, original_engine):
    seed, _ticks, wait, code = settings(run)
    if (obs["seed"], obs["arm"], obs["seen"]["sha256"]) != (seed, run["arm"], run["final"]):
        raise ValueError("checkpoint or condition changed")
    qs = known(seed)
    train = metrics(qs, t.decode(obs["seen"], code, qs, engine, wait))
    testqs = m.n.probes(m.words(seed)[1])
    raw = run["observations"][-1]
    if raw["sha256"] != run["final"]:
        raise ValueError("model differs from source responses")
    baseline = t.decode(raw, code, testqs, original_engine, wait)
    first = {q.prompt: ids[0] for q, ids in zip(testqs, raw["ids"], strict=True)}
    test = metrics([h.hint(b, a, i) for a, i, b, _ in counterfactuals(seed)], baseline)
    rms = defaultdict(list)
    for (kind, stage, *_), values in zip(
        distances(seed, wait), unpack(obs["distances"], D, inputs(seed, wait)), strict=True
    ):
        if not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError("invalid distance")
        rms[kind, stage].append(values)
    empty = {}
    logits = defaultdict(list)
    for (kind, cut, animal, a, b), (yes, no, value, other) in zip(
        cuts(seed), unpack(obs["scores"], L, timelines(seed)), strict=True
    ):
        i, j = (code.index[k[0]] for k in (z.CATEGORY[animal], z.UNKNOWN))
        if (
            other in (i, j)
            or other >= len(code.vocab)
            or not all(map(math.isfinite, (yes, no, value)))
        ):
            raise ValueError("invalid score")
        winner = max((yes, i), (no, j), (value, other))[1]
        if cut == "intact" and winner != first[a + b]:
            raise ValueError("full sequence and segmented observation disagree")
        if cut == "empty":
            # The known definition and the animal can no longer affect this reply.
            seen = empty.setdefault(b, (winner, max(yes, no, value)))
            if seen != (winner, max(yes, no, value)):
                raise ValueError("empty intervention retains history")
        logits[kind, cut].append(
            (yes - no, winner == (i if kind == "same" else j), winner != first[a + b])
        )
    return train, test, rms, logits


def describe(source, data):
    groups = defaultdict(list)
    for run, obs in zip(source["runs"], data["runs"], strict=True):
        groups[run["arm"]].append(analyze(run, obs, data["engine"], source["engine"]))
    print(
        "arm seen same/front/end/change/both-end, held same/front/end/change/both-end, first hits on match, end, both, changed under each cut"
    )
    for arm, values in groups.items():
        train, test, rms, logits = zip(*values, strict=True)
        s = [sum(col, Counter()) for col in (train, test)]

        def hits(kind, cut, rows=logits):
            return [x for run in rows for x in run[kind, cut]]

        print(arm, *(x[k] for x in s for k in (*MODES, "both-end")), end=" ")
        for cut in CUTS:
            a, b = (hits(k, cut) for k in ("same", "end"))
            print(
                sum(x[1] for x in a),
                sum(x[1] for x in b),
                sum(x[1] and y[1] for x, y in zip(a, b, strict=True)),
                sum(x[2] for k in MODES for x in hits(k, cut)),
                end=" ",
            )
        print()
        for kind in MODES[1:]:
            print(arm, kind, "median input/core/output/trace", end=" ")
            for stage in STAGES:
                measurements = chain.from_iterable(v[kind, stage] for v in rms)
                print(*(f"{median(col):.6g}" for col in zip(*measurements, strict=True)), end=" ")
            print(
                "intact yes minus no on match, foil",
                *(f"{median(x[0] for x in hits(k, 'intact')):.6g}" for k in ("same", kind)),
            )
    records = [
        row
        for obs in data["runs"]
        for row in (obs["seen"], obs["distances"]["costs"], obs["scores"]["costs"])
    ]
    print("cpu,KiB", sum(a["cpu_s"] for a in records), max(a["peak_rss_kib"] for a in records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    source = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, probe(args.root, args.binary, source, args.jobs))
    describe(source, r.read(args.archive))
