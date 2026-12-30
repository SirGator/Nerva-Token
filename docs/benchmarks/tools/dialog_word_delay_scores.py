"""Do equal and different histories still yield the right logit order under a competing dot?"""

import argparse
import math
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

import dialog_word_distance as d

w, r, p = d.w, d.r, d.paths
# Save all outputs. This is diagnostic only, never suppress a port for generation.
SCORES = struct.Struct("<" + "f" * len(w.SYMBOLS))
LOCATIONS = (0, 2, 3, 5)
A, B, DOT = map(w.SYMBOLS.index, "12.")


def requests(groups):
    qs = d.b.questions({"novel": groups})
    for n, at, q in product(d.DELAYS, LOCATIONS, qs):
        left, right = q.prompt[:at], q.prompt[at:]
        yield n, at, q, f"{left.encode().hex()}\t{n}\tintact\t{right.encode().hex()}\n"


def finite(v):
    if len(v) != len(w.SYMBOLS) or not all(map(math.isfinite, v)):
        raise ValueError("invalid logit vector")
    return v


def measure(run, root, binary):
    seed = run["seed"]
    path = root / run["arm"] / str(seed) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("wrong frozen graph")
    cases = list(requests(d.e.panel(seed)["novel"]))

    def pack(stream):
        data = bytearray()
        for (n, _, q, _), line in zip(cases, stream, strict=True):
            ticks, *values = line.split()
            if int(ticks) != len(q.prompt) + 2 + n:
                raise ValueError("wrong clock")
            data.extend(SCORES.pack(*finite(list(map(float, values)))))
        return bytes(data)

    outcome = p.replay(
        [binary, "timeline", path, "--response-wait", "2"], "".join(v[-1] for v in cases), pack
    )
    return dict(arm=run["arm"], seed=seed, sha256=run["final"], **outcome)


def frozen(source, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(measure, x, root, binary) for x in source["runs"]]
        return {"engine": w.engines.digest(binary), "runs": [f.result() for f in fs]}


def winner(v):
    return max(range(len(v)), key=lambda i: (v[i], i))


def contrast(v):
    a, b, c, g = v
    return ((a - b) - (c - g)) / 4, min(a, g) - max(b, c), min(b, c) - max(a, g)


def panel(groups, outputs, *, margins=None):
    """Fixed target signs. Separability requires all positives above all negatives."""
    scores = {name: v[A] - v[B] for name, v in outputs.items()}
    row = Counter()
    for group in groups:
        right = [scores[q.prompt] for q in group if q.answer == "1."]
        wrong = [scores[q.prompt] for q in group if q.answer == "2."]
        if len(right) != 1 or len(wrong) + 1 != len(group):
            raise ValueError("expected one match per sample")
        row["strict"] += all(w.SYMBOLS[winner(outputs[q.prompt])] == q.answer[0] for q in group)
        row["sign"] += right[0] > 0 > max(wrong)
        row["rank"] += right[0] > max(wrong)
    row["dot"] = sum(winner(v) == DOT for v in outputs.values())
    gaps = []
    for group in groups:
        a = group[0].prompt[:2]
        b = a[::-1]
        if a < b:
            v = [scores[x + "?" + y] for x, y in product((a, b), repeat=2)]
            gap, normal, inverted = contrast(v)
            if margins is not None:
                margins.append((gap, normal, inverted))
            row["negative"] += gap < -1e-4
            row["opposite"] += inverted > 0
            row["positive"] += gap > 0
            row["robust"] += gap > 1e-4
            row["separate"] += normal > 0
            row["ordered"] += min(v[0], v[3]) > 0 > max(v[1], v[2])
            gaps.append(gap)
    return row, gaps


def extract(run, raw, obs, *, margins=None):
    identity = (run["seed"], run["arm"], run["final"])
    if any((v["seed"], v["arm"], v["sha256"]) != identity for v in (raw, obs)):
        raise ValueError("wrong checkpoint")
    groups = d.e.panel(run["seed"])["novel"]
    seq = list(d.requests(groups))
    baseline = {
        (n, q.prompt): ids[0]
        for (n, cut, q, _), ids in zip(
            seq, p.unpack(raw, d.PAIR, "".join(k[-1] for k in seq)), strict=True
        )
        if cut == "intact"
    }
    cases = list(requests(groups))
    logits = p.unpack(obs, SCORES, "".join(k[-1] for k in cases))
    outputs = {}
    for (n, at, q, _), values in zip(cases, logits, strict=True):
        if at == 2 and winner(values) != baseline[n, q.prompt]:
            raise ValueError("winner differs from free generation")
        if n == 0 and at != 0 and values != outputs[0, 0][q.prompt]:
            raise ValueError("zero delay changes the task")
        outputs.setdefault((n, at), {})[q.prompt] = finite(values)
    for (n, at), values in outputs.items():
        keep = None if margins is None else margins.setdefault((at, n), [])
        yield n, at, *panel(groups, values, margins=keep)


def reversals(before, after):
    # For no gain change the best additive fit has error abs(G0-G1).
    # If timestamps can also change the common gain, increasing a
    # nonnegative gain only worsens a sign reversal, so zero is optimal.
    out = []
    for (old, normal, _), (new, _, inverted) in zip(before, after, strict=True):
        if normal > 0 and inverted > 0:
            if old <= 0 or new >= 0 or old - new + 1e-10 < (normal + inverted) / 2:
                raise ValueError("inconsistent interaction bound")
            out.append((old - new, -new))
    return out


def describe(source, raw, archive):
    if len(archive["engine"]) != 64 or raw["engine"] != archive["engine"]:
        raise ValueError("wrong replay binary")
    totals = {}
    gaps = {}
    margins = {}
    for seed, run, first, obs in zip(
        d.check.SEEDS, source["runs"], raw["runs"], archive["runs"], strict=True
    ):
        if (seed, "A") != (run["seed"], run["arm"]):
            raise ValueError("wrong graph order")
        for n, at, v, g in extract(run, first, obs, margins=margins):
            totals.setdefault((at, n), Counter()).update(v)
            gaps.setdefault((at, n), []).extend(g)
    print(
        "position delay strict sign rank dot ordered separate positive robust negative opposite median"
    )
    for at, n in product(LOCATIONS, d.DELAYS):
        row = totals[at, n]
        print(
            at,
            n,
            *(
                row[k]
                for k in (
                    "strict",
                    "sign",
                    "rank",
                    "dot",
                    "ordered",
                    "separate",
                    "positive",
                    "robust",
                    "negative",
                    "opposite",
                )
            ),
            f"{median(gaps[at, n]):.7g}",
        )
    print(
        "order reversal ref_index ref_duration new_index new_duration count median_error fixed_gain free_gain"
    )
    for n, at in product((1, 2, 3), (2, 3, 5)):
        for ref in (0, n):
            out = reversals(margins[0, ref], margins[at, n])
            print(
                "switch",
                0,
                ref,
                at,
                n,
                len(out),
                *(f"{median(x):.6g}" for x in zip(*out, strict=True)),
            )
    costs = [x["costs"] for x in archive["runs"]]
    print(
        "n,cpu,KiB",
        len(costs) * 144 * len(LOCATIONS) * len(d.DELAYS),
        sum(x["cpu_s"] for x in costs),
        max(x["peak_rss_kib"] for x in costs),
    )
    return totals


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
        r.write(a.archive, frozen(base, a.root, a.binary, a.jobs))
    describe(base, r.read(a.archive.with_name("distance.json.gz")), r.read(a.archive))
