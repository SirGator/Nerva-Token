"""Causal transfer of cell groups for a fixed question after two different histories."""

import argparse
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

import dialog_word_order_paths as p

m, h, z, w, r, t = p.m, p.h, p.z, p.w, p.r, p.t
KINDS = ("end", "change")
STAGES = ("name", "sentence", "request", "question")
BITS = ("inputs", "core", "outputs", "other")
MASKS = tuple(range(16))


def probes(seed):
    for a, i, b, kind in p.counterfactuals(seed):
        if kind not in KINDS:
            continue
        x, y = h.hint(a, a, i).prompt, h.hint(b, a, i).prompt
        before = len(z.introduce(a, i))
        offsets = (len("Ein " + a), before, before + len(z.QUERY["value"]), len(x) - 1)
        for stage, where in zip(STAGES, offsets, strict=True):
            if x[where:] != y[where:]:
                raise ValueError("continuations differ")
            yield stage, kind, i, x[:where], y[:where], x[where:]


def requests(seed, wait):
    return "".join(
        f"{a.encode().hex()}\t{b.encode().hex()}\t{c.encode().hex()}\t{wait}\n"
        for _, _, _, a, b, c in probes(seed)
    )


def output_ids(code, i):
    return code.index[z.CATEGORY[i][0]], code.index[z.UNKNOWN[0]]


def pack(lines, seed, ticks, wait, code):
    out = []
    rows = product(probes(seed), MASKS)
    for ((_, _, i, x, y, c), mask), line in zip(rows, lines, strict=True):
        step, selection, *v = line.split()
        values = list(map(float, v))
        if (
            len(code.encode(x)) != len(code.encode(y))
            or code.encode(x) + code.encode(c) != code.encode(x + c)
            or code.encode(y) + code.encode(c) != code.encode(y + c)
            or int(step) != ticks * len(code.encode(x + c)) + wait
            or int(selection) != mask
            or len(values) != len(code.vocab)
            or not all(map(math.isfinite, values))
        ):
            raise ValueError("unaligned intervention")
        yes, no = output_ids(code, i)
        other = max(
            (j for j in range(len(values)) if j not in (yes, no)), key=lambda j: (values[j], j)
        )
        out.append(p.L.pack(values[yes], values[no], values[other], other))
    return b"".join(out)


def select(data, arm, epochs):
    rows = [run for run in data["runs"] if run["arm"] == arm]
    seeds = [row["seed"] for row in rows]
    if not seeds or tuple(seeds) != tuple(data["seeds"]) or len(set(seeds)) != len(seeds):
        raise ValueError("expected one graph per seed")
    if (
        not epochs
        or min(epochs) < 1
        or len(set(epochs)) != len(epochs)
        or any(max(epochs) > len(x["observations"]) for x in rows)
    ):
        raise ValueError("invalid stages")
    return product(rows, epochs)


def measure(root, binary, run, epoch):
    seed, ticks, wait, code = p.settings(run)
    f = root / run["arm"] / str(seed) / f"{epoch}.nvt"
    digest = w.engines.digest(f)
    if digest != run["observations"][epoch - 1]["sha256"]:
        raise ValueError("snapshot changed")
    result = p.replay(
        [binary, "transfer", f],
        requests(seed, wait),
        lambda lines: pack(lines, seed, ticks, wait, code),
    )
    return dict(seed=seed, epoch=epoch, sha256=digest, **result)


def execute(root, binary, data, arm, epochs, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        trials = [
            pool.submit(measure, root, binary, run, k) for run, k in select(data, arm, epochs)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "arm": arm,
            "epochs": epochs,
            "records": [f.result() for f in trials],
        }


def classify(hist, yes, no):
    # Compare both directions. An individual group may flip neither,
    # one or both. Also measure whether the entire 16-choice profile
    # follows just one bit. Other vocabulary ports can win.
    if len(hist) != 16 or yes == no:
        raise ValueError("need a full table and distinct targets")
    out = Counter(n=1, same=hist[0] == yes, foil=hist[15] == no)
    if hist[0] == yes and hist[15] == no:
        out["paired"] = 1
        for bit, key in enumerate(BITS):
            target = 1 << bit
            out[key] = hist[target] == no and hist[15 ^ target] == yes
            out["only_" + key] = all(x == (no if k & target else yes) for k, x in enumerate(hist))
        for mask in MASKS:
            out[mask] = hist[mask] == no and hist[15 ^ mask] == yes
        # Monotonicity is checked one group at a time. Transitivity then
        # covers all nested subsets. See Dynamics.BranchTransfer in Lean.
        out["inconsistent"] = any(
            (hist[s] == no and hist[s | bit] != no) or (hist[s | bit] == yes and hist[s] != yes)
            for s in MASKS
            for bit in (1, 2, 4, 8)
            if not s & bit
        )
        out["overlap"] = sum(out[k] for k in BITS) > 1
        if not out["inconsistent"] and any(out[k] != out["only_" + k] for k in BITS):
            raise ValueError("monotone response contradicts switch theorem")
        if sum(out["only_" + k] for k in BITS) > 1:
            raise ValueError("multiple exclusive dependencies")
    return out


def analyze(run, epoch, record, engine):
    seed, _ticks, wait, code = p.settings(run)
    raw = run["observations"][epoch - 1]
    if (record["seed"], record["epoch"], record["sha256"]) != (seed, epoch, raw["sha256"]):
        raise ValueError("source changed")
    qs = m.n.probes(m.words(seed)[1])
    t.decode(raw, code, qs, engine, wait)
    refs = {q.prompt: ids[0] for q, ids in zip(qs, raw["ids"], strict=True)}
    blocks = p.unpack(record, p.L, requests(seed, wait))
    result = defaultdict(Counter)
    shifts = defaultdict(list)
    for stage, kind, i, x, y, c in probes(seed):
        yes, no = output_ids(code, i)
        hist = []
        margin = []
        for _ in MASKS:
            a, b, u, j = next(blocks)
            if j in (yes, no) or j >= len(code.vocab) or not all(map(math.isfinite, (a, b, u))):
                raise ValueError("malformed logits")
            hist.append(max((a, yes), (b, no), (u, j))[1])
            margin.append(a - b)
        if hist[0] != refs[x + c] or hist[15] != refs[y + c]:
            raise ValueError("ordinary answers and unaltered branch endpoints disagree")
        result[stage, kind].update(classify(hist, yes, no))
        shifts[stage, kind].append(margin)
    if next(blocks, None) is not None:
        raise ValueError("extra mask")
    return result, shifts


def describe(source, data):
    if data["version"] != 1:
        raise ValueError("unknown format")
    measures = {}
    n = 0
    peak = 0
    print(
        "seed epoch kind stage same foil paired",
        *BITS,
        *("only_" + k for k in BITS),
        "cell-union overlap inconsistent median-gap",
    )
    for (run, k), obs in zip(
        select(source, data["arm"], data["epochs"]), data["records"], strict=True
    ):
        s = run["seed"]
        hits, shifts = analyze(run, k, obs, source["engine"])
        measures[s, k] = hits
        n += obs["costs"]["cpu_s"]
        peak = max(peak, obs["costs"]["peak_rss_kib"])
        for kind, stage in product(KINDS, STAGES):
            f = hits[stage, kind]
            print(
                s,
                k,
                kind,
                stage,
                f["same"],
                f["foil"],
                f["paired"],
                *(f[b] for b in BITS),
                *(f["only_" + b] for b in BITS),
                f[7],
                f["overlap"],
                f["inconsistent"],
                round(median(v[0] - v[15] for v in shifts[stage, kind]), 4),
            )
    print("cpu,KiB", round(n, 3), peak)
    return measures


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--arm", default="finish")
    cli.add_argument("--epochs", type=int, nargs="+", default=[2, 3, 4])
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    source = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(
            args.archive, execute(args.root, args.binary, source, args.arm, args.epochs, args.jobs)
        )
    describe(source, r.read(args.archive))
