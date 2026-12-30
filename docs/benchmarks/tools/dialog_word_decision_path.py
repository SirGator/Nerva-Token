"""Follow the change of causal influence along the query, preserving the original graph."""

import argparse
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dialog_word_decision_cells as d

c, p, r = d.c, d.p, d.r
STEPS = (23, 24, 25, 26, 27)
BITS = (1, 2, 4, 8)


def trials(seed, code):
    rows = list(c.rhythm.panel(seed))
    for j, (animal, same, text, x, y) in enumerate(rows):
        if not same:
            continue
        foil = rows[j ^ 2][2]
        for step, pos in zip(STEPS, (y, y + 2, y + 4, y + 6, len(text)), strict=True):
            left, right, tail = text[:pos], foil[:pos], text[pos:]
            if not (
                tail == foil[pos:]
                and all(
                    code.encode(s[:pos]) + code.encode(tail) == code.encode(s)
                    and len(code.encode(s[:pos])) == step
                    for s in (text, foil)
                )
            ):
                raise ValueError("unmatched prefix")
            a, b = code.encode(left), code.encode(right)
            if [i for i in range(step) if a[i] != b[i]] != [3, 4] or a[3:5] != b[3:5][::-1]:
                raise ValueError("only the order in the definition may change")
            for clock, gap in zip(d.CL, (None, *c.pop.GAPS), strict=True):
                entry = [left.encode().hex(), right.encode().hex(), tail.encode().hex(), "2"]
                if gap is not None:
                    entry += [str(gap), str(gap)]
                yield step, animal, j, clock, 29 + (gap is not None), "\t".join(entry) + "\n"


def collect(run, root, binary):
    seed, t, wait, code = p.settings(run)
    f = root / run["arm"] / str(seed) / "model.nvt"
    if (t, wait) != (1, 2) or p.w.engines.digest(f) != run["final"]:
        raise ValueError("mismatched graph or clock")
    panel = list(trials(seed, code))
    if len(panel) != 1920:
        raise ValueError("wrong number of trials")
    return c.replay(run, None, panel, binary, f, code)


def measure(data, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        fs = [
            pool.submit(collect, run, root, binary)
            for run in data["runs"]
            if run["arm"] == "finish"
        ]
        return {"engine": p.w.engines.digest(binary), "runs": [f.result() for f in fs]}


def classify(left, right, yes, no):
    # For each of the two questions, A is the matching definition
    # and B is the nonmatching one. Use the same group intervention
    # in both directions. An unrelated winner counts against it.
    if len(left) != 16 or len(right) != 16 or yes == no:
        raise ValueError("two complete group cubes required")
    links = {i for i in range(16) if all(h[i] == no and h[15 - i] == yes for h in (left, right))}
    correct = 15 in links
    if not correct:
        return None
    strict = [
        b
        for b in BITS
        if all(value == (no if i & b else yes) for h in (left, right) for i, value in enumerate(h))
    ]
    if len(strict) > 1 or any(b not in links for b in strict):
        raise ValueError("inconsistent decision cube")
    minimal = tuple(sorted(i for i in links if not any(j != i and j & i == j for j in links)))
    return links, strict[0] if strict else 0, minimal


def reference_blocks(run, source, code):
    """Recover the independent cell-sweep records for both endpoints and core transfers."""
    if (source["arm"], source["seed"], source["sha256"]) != ("finish", run["seed"], run["final"]):
        raise ValueError("unmatched single-cell checkpoint")
    stream = [
        (known, *trial) for known in (True, False) for trial in d.trials(run["seed"], code, known)
    ]
    it = p.unpack(source, p.L, "".join(t[-1] for t in stream))
    result = {}
    for known, _, _, _, _, _, line in stream:
        block = tuple(next(it) for _ in range(4 + 2 * c.pop.WIDTH))
        if not known:
            key = line.removesuffix("\tsingle\n") + "\n"
            if key in result:
                raise ValueError("duplicate cell-sweep comparison")
            result[key] = block[:4]
    if next(it, None) is not None or len(result) != 768:
        raise ValueError("incorrect cell-sweep length")
    return result


def nonmonotone(links):
    """Transferring some extra cell groups can invalidate a previously successful exchange."""
    return any(i & j == i and j not in links for i in links for j in range(16))


def trace(run, probe, table, engine, source=None):
    seed, t, wait, code = p.settings(run)
    if (t, wait) != (1, 2) or (probe["arm"], probe["seed"], probe["sha256"]) != (
        "finish",
        seed,
        run["final"],
    ):
        raise ValueError("unexpected checkpoint")
    ref = c.rhythm.grid(run, table, engine)
    events = list(trials(seed, code))
    it = p.unpack(probe, p.L, "".join(x[-1] for x in events))
    seen = {}
    groups = {}
    endpoints = reference_blocks(run, source, code) if source is not None else {}
    for step, animal, q, clock, _, line in events:
        yes, no = c.cells.output_ids(code, animal)
        block = []
        scores = [next(it) for _ in range(16)]
        if (
            source is not None
            and step in (23, 27)
            and tuple(scores[i] for i in (0, 15, 2, 13)) != endpoints.pop(line)
        ):
            raise ValueError("single-cell and group sweeps disagree")
        for y, n, v, k in scores:
            if k in (yes, no) or k >= len(code.vocab) or not all(map(math.isfinite, (y, n, v))):
                raise ValueError("invalid outsider or scores")
            block.append((max((y, yes), (n, no), (v, k))[1], y - n))
        for idx, j in ((0, q), (15, q ^ 2)):
            if block[idx] != (ref[j][clock][0], ref[j][clock][2]):
                raise ValueError("unmodified decisions differ from original replay")
        key = (clock, q // 4)
        picks = [x[0] for x in block]
        if q % 4 == 0:
            seen[step, key] = picks
        elif q % 4 == 3:
            pair = classify(seen.pop((step, key)), picks, yes, no)
            groups.setdefault(key, {})[step] = pair
        else:
            raise ValueError("missing complementary question")
    if len(groups) != 192 or seen or endpoints or next(it, None) is not None:
        raise ValueError("incomplete trial")
    for (clock, q), path in groups.items():
        if tuple(path) != STEPS or len({v is None for v in path.values()}) != 1:
            raise ValueError("eligibility changed with cut")
        if path[23] is not None:
            yield {"seed": seed, "clock": clock, "query": q, "path": path}


def report(data, timing, archive, reference=None):
    if (
        len(archive["engine"]) != 64
        or data["seeds"] != list(range(16768, 16788))
        or data["arms"] != ["finish", "shuffle"]
    ):
        raise ValueError("wrong study")
    selected = [
        (a, b) for a, b in zip(data["runs"], timing["runs"], strict=True) if a["arm"] == "finish"
    ]
    rows = []
    if reference is not None:
        if reference["engine"] != archive["engine"]:
            raise ValueError("inconsistent probe binary")
        by_seed = [q for q in reference["runs"] if q["arm"] == "finish"]
    else:
        by_seed = [None] * len(selected)
    for seed, (run, table), obs, src in zip(
        data["seeds"], selected, archive["runs"], by_seed, strict=True
    ):
        if run["seed"] != seed:
            raise ValueError("reordered study")
        rows.extend(trace(run, obs, table, data["engine"], src))
    if reference is not None:
        print("verified independent original and core scores", len(by_seed) * 768 * 4)
    print("clock cut n switches(1/2/4/8) strict(1/2/4/8) minimal-size(1-4) top-minimal")
    for clock in ("all", *d.CL):
        subset = [x for x in rows if clock == "all" or x["clock"] == clock]
        for s in STEPS:
            traces = [x["path"][s] for x in subset]
            minimum = Counter(min(x.bit_count() for x in a[2]) for a in traces)
            print(
                clock,
                s,
                len(traces),
                *(sum(b in q[0] for q in traces) for b in BITS),
                *(sum(b == q[1] for q in traces) for b in BITS),
                *(minimum[k] for k in range(1, 5)),
                Counter(q[2] for q in traces).most_common(4),
                "nonmonotone",
                sum(nonmonotone(q[0]) for q in traces),
                "residual-needed",
                sum(all(v & 8 for v in q[0]) for q in traces),
            )
        for j in (0, 1):
            patterns = Counter(
                tuple(
                    t[j] if j else tuple(b for b in BITS if b in t[j]) for t in x["path"].values()
                )
                for x in subset
            )
            print(clock, ("sufficient", "strict")[j], patterns.most_common(6))
        print(
            clock,
            "input-to-core",
            sum(1 in x["path"][23][0] and 2 in x["path"][27][0] for x in subset),
            sum(x["path"][23][1] == 1 and x["path"][27][1] == 2 for x in subset),
        )
    costs = [x["costs"] for x in archive["runs"]]
    print(
        "elapsed_s",
        sum(v["elapsed_s"] for v in costs),
        "cpu_s",
        sum(v["cpu_s"] for v in costs),
        "peak_kib",
        max(v["peak_rss_kib"] for v in costs),
    )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    folder = args.archive.parent
    data, timing = [r.read(folder / (item + ".json.gz")) for item in ("suffix-check", "rhythm")]
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, measure(data, args.root, args.binary, args.jobs))
    report(data, timing, r.read(args.archive), r.read(folder / "decision-cells.json.gz"))
