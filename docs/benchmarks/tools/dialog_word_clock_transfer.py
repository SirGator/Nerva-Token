"""Separate order and timing by exchanging groups after aligned pulses."""

import argparse
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_rhythm as rhythm
import dialog_word_transfer_cells as cells

p, r = rhythm.p, rhythm.r
CLOCKS = ("definition-after", "definition-before")
STAGES = ("name", "sentence", "request")
# Four corners for a fixed question. Match and foil are compared for each
# clock, and the same two clocks are compared for each definition.
CONTRASTS = ("order-after", "order-before", "time-match", "time-foil")


def comparisons(seed, code):
    panel = list(rhythm.panel(seed))
    for j, row in enumerate(panel):
        animal, same, text, x, y = row
        if not same:
            continue
        foil = panel[j ^ 2][2]
        words = (text, foil)
        for stage, where in zip(
            STAGES, (x + 6, len(p.z.introduce(text[x : x + 6], animal)), y), strict=True
        ):
            left = code.encode(text[:where])
            right = code.encode(foil[:where])
            tail = text[where:]
            if not (
                where > x + 4
                and tail == foil[where:]
                and len(left) == len(right)
                and all(code.encode(w[:where]) + code.encode(tail) == code.encode(w) for w in words)
            ):
                raise ValueError("unmatched token continuation")
            after, before = (len(code.encode(text[: x + k])) for k in (6, 2))
            if left[before:after] != right[before:after][::-1] or after - before != 2:
                raise ValueError("expected exchanged suffix ports")
            corners = ((0, 0), (1, 0), (0, 1), (1, 1))
            for kind, (a, b) in zip(CONTRASTS, ((0, 1), (2, 3), (0, 2), (1, 3)), strict=True):
                (ia, ca), (ib, cb) = corners[a], corners[b]
                start = words[ia][:where]
                end = words[ib][:where]
                entry = (
                    start.encode().hex(),
                    end.encode().hex(),
                    tail.encode().hex(),
                    "2",
                    str((after, before)[ca]),
                    str((after, before)[cb]),
                )
                yield (
                    stage,
                    kind,
                    animal,
                    j,
                    (j ^ (ia * 2), CLOCKS[ca]),
                    (j ^ (ib * 2), CLOCKS[cb]),
                    len(code.encode(text)) + 3,
                    "\t".join(entry) + "\n",
                )


def collect(run, root, binary):
    seed, t, wait, code = p.settings(run)
    f = root / run["arm"] / str(seed) / "model.nvt"
    if (t, wait) != (1, 2) or p.w.engines.digest(f) != run["final"]:
        raise ValueError("unaligned clock or checkpoint")
    trials = list(comparisons(seed, code))

    def pack(lines):
        out = []
        for (case, mask), line in zip(product(trials, cells.MASKS), lines, strict=True):
            tick, part, *scores = line.split()
            v = list(map(float, scores))
            yes, no = cells.output_ids(code, case[2])
            if (
                int(tick) != case[-2]
                or int(part) != mask
                or len(v) != len(code.vocab)
                or not all(map(math.isfinite, v))
            ):
                raise ValueError("wrong clock, group or logits")
            high = max((v[k], k) for k in range(len(v)) if k not in (yes, no))
            out.append(p.L.pack(v[yes], v[no], *high))
        return b"".join(out)

    result = p.replay([binary, "transfer", f], "".join(q[-1] for q in trials), pack)
    return dict(seed=seed, arm=run["arm"], sha256=run["final"], **result)


def measure(source, root, binary, arm, jobs):
    runs = [run for run in source["runs"] if run["arm"] == arm]
    if not runs or [q["seed"] for q in runs] != list(source["seeds"]):
        raise ValueError("missing graph")
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(collect, run, root, binary) for run in runs]
        return {"engine": p.w.engines.digest(binary), "arm": arm, "runs": [f.result() for f in fs]}


def segment(yes, no, orders):
    result = Counter()
    for clock, hist in enumerate(orders[:2]):
        q = cells.classify(hist, yes, no)
        for k in ("paired", *cells.BITS, *("only_" + u for u in cells.BITS), "inconsistent"):
            result[clock, k] = q[k]
    # The mixtures use exactly the same definition in each branch.
    matched, foil = orders[2:]
    if (matched[0], foil[0], matched[15], foil[15]) != (
        orders[0][0],
        orders[0][15],
        orders[1][0],
        orders[1][15],
    ):
        raise ValueError("the two intervention routes disagree on a control")
    hits = [u == yes and v == no for u, v in zip(matched, foil, strict=True)]
    result["lost"] = hits[0] and not hits[15]
    result["gained"] = not hits[0] and hits[15]
    result["preserved"] = hits[0] and hits[15]
    for mask, hit in enumerate(hits):
        result["pair", mask] = hit
        result["recover", mask] = result["lost"] and hit
        result["only", mask] = result["lost"] and hit and not hits[mask ^ 15]
        result["new", mask] = hit and not hits[0] and not hits[15]
    result["new_any"] = any(hits) and not hits[0] and not hits[15]
    return result


def analyze(run, obs, table, engine):
    seed, _, _, code = p.settings(run)
    if (obs["seed"], obs["arm"], obs["sha256"]) != (seed, run["arm"], run["final"]):
        raise ValueError("mismatched branches")
    refs = rhythm.grid(run, table, engine)
    cases = list(comparisons(seed, code))
    blocks = p.unpack(obs, p.L, "".join(q[-1] for q in cases))
    result = {k: Counter() for k in STAGES}
    orders = []
    for stage, kind, animal, _j, left, right, _, _ in cases:
        yes, no = cells.output_ids(code, animal)
        hist = []
        for mask in cells.MASKS:
            y, n, v, k = next(blocks)
            if k in (yes, no) or k >= len(code.vocab) or not all(map(math.isfinite, (y, n, v))):
                raise ValueError("bad response")
            selected = max((y, yes), (n, no), (v, k))[1]
            if mask in (0, 15):
                i, label = left if not mask else right
                winner, _, diff = refs[i][label]
                if (winner, diff) != (selected, y - n):
                    raise ValueError("endpoint differs from ordinary silent tick replay")
            hist.append(selected)
        if CONTRASTS[len(orders)] != kind:
            raise ValueError("wrong order")
        orders.append(hist)
        if len(orders) == 4:
            result[stage].update(segment(yes, no, orders))
            orders = []
    if orders or next(blocks, None) is not None or len(cases) != 96 * len(STAGES) * len(CONTRASTS):
        raise ValueError("incomplete or surplus block")
    return result


def describe(source, timing, data):
    if len(source["runs"]) != len(timing["runs"]):
        raise ValueError("missing reference")
    both = [
        z for z in zip(source["runs"], timing["runs"], strict=True) if z[0]["arm"] == data["arm"]
    ]
    results = [
        analyze(run, obs, t, source["engine"])
        for (run, t), obs in zip(both, data["runs"], strict=True)
    ]
    if not results or [run["seed"] for run, _ in both] != source["seeds"]:
        raise ValueError("unmatched runs")
    for stage in STAGES:
        group = Counter()
        for by in results:
            group.update(by[stage])
        print(
            stage,
            "lost kept gained new_any",
            *(group[k] for k in ("lost", "preserved", "gained", "new_any")),
        )
        fields = ("paired", *cells.BITS, *("only_" + u for u in cells.BITS), "inconsistent")
        print("order", *fields)
        for j, k in enumerate(CLOCKS):
            print(k, *(group[j, f] for f in fields))
        for k in ("pair", "recover", "only", "new"):
            print(k, *(group[k, m] for m in cells.MASKS))
        for mask in (14, 13, 11, 7):
            print("recover", mask, *(by[stage]["recover", mask] for by in results))
    print(
        "cpu_s elapsed_s peak_rss_kib",
        *(
            op(row["costs"][k] for row in data["runs"])
            for op, k in ((sum, "cpu_s"), (sum, "elapsed_s"), (max, "peak_rss_kib"))
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("rhythm", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--arm", default="finish")
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    source = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, measure(source, args.root, args.binary, args.arm, args.jobs))
    describe(source, r.read(args.rhythm), r.read(args.archive))
