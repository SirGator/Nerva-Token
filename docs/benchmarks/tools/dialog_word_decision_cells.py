"""Causal effects before the repeated name and after the complete question."""

import argparse
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

import dialog_word_single_cells as c

r, p, pop = c.r, c.p, c.pop
CL = ("natural", *c.CLOCKS)
CUTS = ("before", "question")


def panel(seed, familiar):
    train, new = p.m.words(seed)
    endings = {x[2:] for x in new}
    words = [a for a in (train if familiar else new) if a[2:] in endings]
    for a in words:
        b = a[:2] + a[4:] + a[2:4]
        if b not in words:
            raise ValueError("unbalanced name panel")
        if a > b:
            continue
        for animal in p.z.CATEGORY:
            for i, j in product((a, b), repeat=2):
                prompt = p.h.hint(i, j, animal).prompt
                yield animal, i == j, prompt, prompt.index(i), prompt.rindex(j)


def trials(seed, code, familiar):
    rows = list(panel(seed, familiar))
    if len(rows) != 192 or not familiar and rows != list(c.rhythm.panel(seed)):
        raise ValueError("missing words or changed novel panel")
    for j, (animal, same, text, x, y) in enumerate(rows):
        if not same:
            continue
        foil = rows[j ^ 2][2]
        order = code.encode(text[x + 2 : x + 6])
        key = tuple(sorted(order))
        if (
            len(order) != 2
            or code.encode(foil[x + 2 : x + 6]) != order[::-1]
            or code.encode(text[y : y + 6]) != code.encode(text[x : x + 6])
        ):
            raise ValueError("incorrect syllable comparison")
        for cut, pos in zip(CUTS, (y, len(text)), strict=True):
            left, right, tail = text[:pos], foil[:pos], text[pos:]
            if not (
                tail == foil[pos:]
                and all(
                    code.encode(s[:pos]) + code.encode(tail) == code.encode(s)
                    and len(code.encode(s[:pos])) == (23 if cut == "before" else 27)
                    for s in (text, foil)
                )
            ):
                raise ValueError("unmatched prefix")
            for clock, gap in zip(CL, (None, *pop.GAPS), strict=True):
                entry = [left.encode().hex(), right.encode().hex(), tail.encode().hex(), "2"]
                if gap is not None:
                    entry += [str(gap), str(gap)]
                yield (
                    (cut, *key),
                    animal,
                    j,
                    clock,
                    29 + (gap is not None),
                    "\t".join([*entry, "single"]) + "\n",
                )


def collect(run, obs, root, binary):
    seed, t, wait, code = p.settings(run)
    f = root / run["arm"] / str(seed) / "model.nvt"
    if (
        (t, wait) != (1, 2)
        or p.w.engines.digest(f) != run["final"]
        or obs["sha256"] != run["final"]
    ):
        raise ValueError("unmatched checkpoint")
    stream = [item for known in (True, False) for item in trials(seed, code, known)]
    if len(stream) != 1536:
        raise ValueError("missing contexts")
    return c.replay(run, obs["core"], stream, binary, f, code)


def measure(data, obs, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        fs = [
            pool.submit(collect, run, item, root, binary)
            for run, item in zip(data["runs"], obs["runs"], strict=True)
        ]
        return {"engine": p.w.engines.digest(binary), "runs": [f.result() for f in fs]}


# Exclude tiny changes caused by rounding when counting directions.
EPS = 1e-4


def square(left, right, yes, no):
    """Both questions on two fixed histories, with 'match' listed first within each question."""
    if len(left) != len(right) or len(left) != 4 + 2 * pop.WIDTH:
        raise ValueError("unbalanced substitution panel")
    arms = (left, right)
    ok = all(b[0][0] == yes and b[1][0] == no for b in arms)
    initial = sum(b[0][1] - b[1][1] for b in arms)
    m = min(min(b[0][1], -b[1][1]) for b in arms)

    def after(j):
        return min(min(-b[j][1], b[j + 1][1]) for b in arms)

    def observe(j):
        swapped = all(b[j][0] == no and b[j + 1][0] == yes for b in arms)
        values = [x for b in arms for x in (b[0][1] - b[j][1], b[j + 1][1] - b[1][1])]
        final = sum(b[j][1] - b[j + 1][1] for b in arms)
        if not math.isclose(sum(values), initial - final, abs_tol=1e-10):
            raise ValueError("mismatched interaction direction")
        if ok and swapped and min(values) < 0:
            raise ValueError("winner disagrees with score change")
        if ok and swapped and initial - final < 4 * (m + after(j)) - 1e-10:
            raise ValueError("insufficient four-corner interaction change")
        return (int(ok and swapped), int(min(values) > EPS), sum(values) / 4)

    whole = observe(2)
    single = [observe(k) for k in range(4, len(left), 2)]
    total = sum(x[2] for x in single)
    bound = m + after(2) - total
    if whole[0] and abs(whole[2] - total) + 1e-10 < bound:
        raise ValueError("violated residual bound")
    return {
        "ok": ok,
        "initial": initial,
        "whole": whole,
        "single": single,
        "residual": whole[2] - total,
        "shortfall": whole[0] and bound > EPS,
        "reverse_sum": whole[0] and total < -EPS,
    }


def winner(groups):
    # One permanent internal ID per frozen graph and cut. Rank cells on
    # ALL familiar words and clocks, independent of the novel examples.
    if not groups:
        raise ValueError("empty calibration")

    def score(i):
        entries = [g["single"][i] for g in groups]
        return tuple(sum(col) for col in zip(*entries, strict=True))

    return max(range(pop.WIDTH), key=score)


def decode(run, obs, table, probe, engine):
    seed, _, _, code = p.settings(run)
    if (
        any(
            (v["seed"], v["arm"], v["sha256"]) != (seed, run["arm"], run["final"])
            for v in (obs, probe)
        )
        or len(set(obs["core"])) != pop.WIDTH
    ):
        raise ValueError("mismatched frozen graph")
    reference = c.rhythm.grid(run, table, engine)
    cases = [
        (familiar, *item) for familiar in (True, False) for item in trials(seed, code, familiar)
    ]
    scores = p.unpack(probe, p.L, "".join(t[-1] for t in cases))
    outputs = {}
    pending = {}
    by = defaultdict(list)
    for familiar, (cut, i, j), animal, q, clock, _, _ in cases:
        yes, no = c.cells.output_ids(code, animal)
        block = c.outcomes([next(scores) for _ in range(4 + 2 * pop.WIDTH)], yes, no)
        endpoints = outputs.setdefault((familiar, q, clock), block[:2])
        if endpoints != block[:2]:
            raise ValueError("unmodified decisions changed between cuts")
        if not familiar and any(
            x != (reference[jj][clock][0], reference[jj][clock][2])
            for jj, x in zip((q, q ^ 2), block[:2], strict=True)
        ):
            raise ValueError("independent clock replay failed")
        key = familiar, cut, i, j, animal, q // 4, clock
        if q % 4 == 0:
            if key in pending:
                raise ValueError("duplicate left question")
            pending[key] = block
        elif q % 4 == 3:
            by[cut, familiar].append(
                dict(
                    pair=(i, j),
                    animal=animal,
                    clock=clock,
                    **square(pending.pop(key), block, yes, no),
                )
            )
        else:
            raise ValueError("wrong match direction")
    if pending or next(scores, None) is not None or len(outputs) != 768:
        raise ValueError("incomplete or surplus question blocks")
    for cut in CUTS:
        calibration, novel = by[cut, True], by[cut, False]
        if len(calibration) != 192 or len(novel) != 192:
            raise ValueError("incomplete word coverage")
        best = winner(calibration)
        for familiar, group in ((True, calibration), (False, novel)):
            for item in group:
                single = item["single"]
                yield {
                    "arm": run["arm"],
                    "seed": seed,
                    "cut": cut,
                    "known": familiar,
                    "id": obs["core"][best],
                    "clock": item["clock"],
                    "pair": item["pair"],
                    "ok": item["ok"],
                    "whole": item["whole"],
                    "pick": single[best],
                    "ceiling": any(x[0] for x in single),
                    "any_toward": any(x[1] for x in single),
                    "others": sum(x[0] for x in single) - single[best][0],
                    "positive": sum(x[1] for x in single) - single[best][1],
                    "nonadditive": item["residual"],
                    "shortfall": item["shortfall"],
                    "reverse_sum": item["reverse_sum"],
                }


def count(items):
    return [
        len(items),
        sum(x["ok"] for x in items),
        sum(x["whole"][0] for x in items),
        sum(x["ceiling"] for x in items),
        sum(x["pick"][0] for x in items),
        sum(x["others"] for x in items),
        sum(x["whole"][1] for x in items),
        sum(x["any_toward"] for x in items),
        sum(x["pick"][1] for x in items),
        sum(x["positive"] for x in items),
        len({x["seed"] for x in items if x["pick"][0]}),
        len({x["seed"] for x in items if x["whole"][0]}),
        median(x["pick"][2] for x in items),
        median(abs(x["nonadditive"]) for x in items),
        sum(x["shortfall"] for x in items),
        sum(x["reverse_sum"] for x in items),
    ]


def describe(data, obs, timing, intervention):
    if (
        data["seeds"] != list(range(16768, 16788))
        or data["arms"] != ["finish", "shuffle"]
        or not obs["familiar"]
        or obs["scale"] is not None
        or len(intervention["engine"]) != 64
    ):
        raise ValueError("wrong study")
    all_rows = []
    for (s, a), run, k, t, probe in zip(
        product(data["seeds"], data["arms"]),
        *(v["runs"] for v in (data, obs, timing, intervention)),
        strict=True,
    ):
        if (s, a) != (run["seed"], run["arm"]):
            raise ValueError("wrong order")
        subset = list(decode(run, k, t, probe, data["engine"]))
        for cut in CUTS:
            rows = [x for x in subset if not x["known"] and x["cut"] == cut]
            print("held", a, s, cut, rows[0]["id"], *count(rows))
        all_rows.extend(subset)
    print(
        "arm cut panel clock groups eligible whole any pick others whole-direction any-direction pick-direction others-direction pick-graphs whole-graphs median-delta median-abs-residual shortfall reverse-sum"
    )
    for arm, cut, known, clock in product(data["arms"], CUTS, (True, False), ("all", *CL)):
        rows = [
            x
            for x in all_rows
            if (x["arm"], x["cut"], x["known"]) == (arm, cut, known)
            and (clock == "all" or x["clock"] == clock)
        ]
        print(arm, cut, "known" if known else "novel", clock, *count(rows))
    by_key = {(v["arm"], v["seed"], v["cut"]): v["id"] for v in all_rows}
    for arm in data["arms"]:
        print(
            arm,
            "same-cell",
            sum(by_key[arm, s, CUTS[0]] == by_key[arm, s, CUTS[1]] for s in data["seeds"]),
        )
    costs = [x["costs"] for x in intervention["runs"]]
    print(
        "elapsed_s",
        sum(v["elapsed_s"] for v in costs),
        "cpu_s",
        sum(v["cpu_s"] for v in costs),
        "peak_kib",
        max(v["peak_rss_kib"] for v in costs),
    )
    return all_rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    folder = args.archive.parent
    d, k, t = [
        r.read(folder / (item + ".json.gz"))
        for item in ("suffix-check", "suffix-check-population-known", "rhythm")
    ]
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, measure(d, k, args.root, args.binary, args.jobs))
    describe(d, k, t, r.read(args.archive))
