"""Delay both suffix pulses or exchange their relative order on an identical clock."""

import argparse
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_order_paths as p

r = p.r
# Pulse onsets relative to the start of the final three time slots.
# xyz : xy_ -> _xy moves both by one. xy_ -> yx_ also moves both by one.
SITES = ("definition", "question")
SLOTS = ("after", "before", "inside")
RHYTHMS = ("natural", *(f"{a}-{b}" for a, b in product(SITES, SLOTS)))


def panel(seed):
    _, names = p.m.words(seed)
    for a in names:
        b = a[:2] + a[4:] + a[2:4]
        if b not in names or b == a:
            raise ValueError("unbalanced conditioned comparisons")
        if a > b:
            continue
        for animal in p.z.CATEGORY:
            for i, j in product((a, b), repeat=2):
                prompt = p.h.hint(i, j, animal).prompt
                yield animal, i == j, prompt, prompt.index(i), prompt.rindex(j)


def streams(row):
    _animal, _same, text, x, y = row
    yield "natural", text, 0, ""
    for site, start in zip(SITES, (x, y), strict=True):
        for slot, offset in zip(SLOTS, (6, 2, 4), strict=True):
            mid = start + offset
            yield f"{site}-{slot}", text[:mid], 1, text[mid:]


def requests(seed, code, series=streams):
    for row in panel(seed):
        whole = code.encode(row[2])
        for _, a, n, b in series(row):
            if code.encode(a) + code.encode(b) != whole:
                raise ValueError("changed input segmentation")
            yield f"{a.encode().hex()}\t{n}\tintact\t{b.encode().hex()}\n"


def collect(run, root, binary, series=streams):
    seed, t, wait, code = p.settings(run)
    path = root / run["arm"] / str(seed) / "model.nvt"
    if t != 1 or wait != 2 or p.w.engines.digest(path) != run["final"]:
        raise ValueError("unexpected control")

    def pack(f):
        out = []
        for row in panel(seed):
            animal, _, prompt, _, _ = row
            i, j = (code.index[k[0]] for k in (p.z.CATEGORY[animal], p.z.UNKNOWN))
            for _, _, gap, _ in series(row):
                step, *values = next(f).split()
                v = list(map(float, values))
                if (
                    int(step) != len(code.encode(prompt)) + gap + wait
                    or len(v) != len(code.vocab)
                    or not all(map(math.isfinite, v))
                ):
                    raise ValueError("timing mismatch")
                high = max((v[k], k) for k in range(len(v)) if k not in (i, j))
                out.append(p.L.pack(v[i], v[j], *high))
        if next(f, None) is not None:
            raise ValueError("extra row")
        return b"".join(out)

    obs = p.replay(
        [binary, "timeline", path, "--response-wait", str(wait)],
        "".join(requests(seed, code, series)),
        pack,
    )
    return dict(seed=seed, arm=run["arm"], sha256=run["final"], **obs)


def measure(data, root, binary, jobs, series=streams):
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(collect, run, root, binary, series) for run in data["runs"]]
        return {"engine": p.w.engines.digest(binary), "runs": [x.result() for x in futures]}


def grid(run, obs, engine, series=streams):
    seed, t, wait, code = p.settings(run)
    if (
        t != 1
        or wait != 2
        or (seed, run["arm"], run["final"]) != (obs["seed"], obs["arm"], obs["sha256"])
    ):
        raise ValueError("wrong checkpoint or clock")
    qs = p.m.n.probes(p.m.words(seed)[1])
    raw = run["observations"][-1]
    if raw["sha256"] != obs["sha256"]:
        raise ValueError("changed reference")
    p.t.decode(raw, code, qs, engine, wait)
    ref = {q.prompt: ids[0] for q, ids in zip(qs, raw["ids"], strict=True)}
    scores = p.unpack(obs, p.L, "".join(requests(seed, code, series)))
    responses = []
    for row in panel(seed):
        animal, same, prompt, _, _ = row
        i, j = (code.index[k[0]] for k in (p.z.CATEGORY[animal], p.z.UNKNOWN))
        result = {}
        for name, _, _, _ in series(row):
            y, n, v, k = next(scores)
            if k in (i, j) or k >= len(code.vocab) or not all(map(math.isfinite, (y, n, v))):
                raise ValueError("bad winner")
            selected = max((y, i), (n, j), (v, k))[1]
            if name == "natural" and selected != ref[prompt]:
                raise ValueError("unperturbed decision failed to reproduce")
            result[name] = (selected, selected == (i if same else j), y - n)
        responses.append(result)
    if len(responses) != 192 or next(scores, None) is not None:
        raise ValueError("incomplete or surplus comparisons")
    return responses


def assess(rows):
    a = Counter()
    for pos, row in enumerate(rows):
        if pos % 4 == 0:
            group = rows[pos : pos + 4]
            for k in RHYTHMS:
                a["square", k] += all(r[k][1] for r in group)
                a["pairs", k] += sum(group[j][k][1] and group[j + 2][k][1] for j in (0, 1))
            a["square", "all"] += all(r[k][1] for r in group for k in RHYTHMS)
            a["pairs", "all"] += sum(
                all(group[j][k][1] and group[j + 2][k][1] for k in RHYTHMS) for j in (0, 1)
            )
        for site, mask in zip(SITES, (2, 1), strict=True):
            move = f"{site}-before"
            at = f"{site}-after"
            older = row[at]
            shifted = row[move]
            swap = rows[pos ^ mask][at]
            a[site, "shift"] += older[0] != shifted[0]
            a[site, "swap"] += older[0] != swap[0]
            a[site, "signed"] += older[1] and shifted[1] and swap[1]
            a[site, "delta_shift"] += abs(older[2] - shifted[2])
            a[site, "delta_swap"] += abs(older[2] - swap[2])
        for k in RHYTHMS:
            a["hits", k] += row[k][1]
    return a


def describe(source, data):
    if len(data["engine"]) != 64:
        raise ValueError("missing probe binary")
    totals = {}
    labels = (*RHYTHMS, "all")
    print("seed arm pairs", *labels)
    for run, obs in zip(source["runs"], data["runs"], strict=True):
        v = assess(grid(run, obs, source["engine"]))
        k = run["arm"]
        totals.setdefault(k, Counter()).update(v)
        print(run["seed"], k, "pairs", *(v["pairs", key] for key in labels))
    for k, v in totals.items():
        for field in ("hits", "pairs", "square"):
            print(k, field, *(v[field, key] for key in (RHYTHMS if field == "hits" else labels)))
        for site in SITES:
            n = 192 * len(source["seeds"])
            print(
                k,
                site,
                n,
                *(v[site, key] for key in ("shift", "swap", "signed")),
                *(round(v[site, key] / n, 5) for key in ("delta_shift", "delta_swap")),
            )
    costs = [a["costs"] for a in data["runs"]]
    print("cpu,KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    source = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, measure(source, args.root, args.binary, args.jobs))
    describe(source, r.read(args.archive))
