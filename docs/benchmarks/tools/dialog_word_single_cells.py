"""Replay both orders with individual internal cell substitutions, preserving traces."""

import argparse
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

import dialog_word_population as pop
import dialog_word_transfer_cells as cells

rhythm, p, r = pop.spacing.rhythm, pop.p, pop.r
CLOCKS = ("definition-before", "definition-inside", "definition-after")


def selection(run, stim, known):
    # This is the entire selection. The new words and final decisions
    # are not used in choosing the cells, thresholds or time steps.
    code, _, _, states = pop.recover(run, known, stim, True)
    groups = pop.responses(run["seed"], code, states, True)
    return {key: probe for key, g in groups.items() if (probe := pop.choose(pop.intervals(g)))}


def trials(seed, code, chosen):
    panel = list(rhythm.panel(seed))
    for j, (animal, same, text, x, y) in enumerate(panel):
        if not same:
            continue
        foil = panel[j ^ 2][2]
        name = text[x : x + 6]
        i, k = code.encode(name)[-2:]
        if name[2:4] > name[4:]:
            i, k = k, i
        positions = (x + 6, x + 7, x + 10, len(p.z.introduce(name, animal)), y)
        for step, cut in zip(pop.STEPS, positions, strict=True):
            key = (step, i, k)
            if key not in chosen:
                continue
            tail = text[cut:]
            if not (
                tail == foil[cut:]
                and all(
                    code.encode(s[:cut]) + code.encode(tail) == code.encode(s)
                    and len(code.encode(s[:cut])) + 1 == step
                    for s in (text, foil)
                )
            ):
                raise ValueError(f"unmatched token cut at step {step}")
            for gap, clock in zip(pop.GAPS, CLOCKS, strict=True):
                entry = (
                    text[:cut].encode().hex(),
                    foil[:cut].encode().hex(),
                    tail.encode().hex(),
                    "2",
                    str(gap),
                    str(gap),
                    "single",
                )
                yield key, animal, j, clock, len(code.encode(text)) + 3, "\t".join(entry) + "\n"


def labels(core):
    return ["0", "15", "2", "13", *(f"{side}/{i}" for i in core for side in ("a", "b"))]


def collect(run, stim, known, root, binary):
    seed, t, wait, code = p.settings(run)
    f = root / run["arm"] / str(seed) / "model.nvt"
    if (t, wait) != (1, 2) or p.w.engines.digest(f) != run["final"]:
        raise ValueError("wrong checkpoint or clock")
    keys = selection(run, stim, known)
    panel = list(trials(seed, code, keys))
    if len(panel) != 24 * len(keys):
        raise ValueError("missing contexts")
    return replay(run, known["core"], panel, binary, f, code)


def replay(run, core, panel, binary, f, code):
    ids = labels(core) if core is not None else [str(i) for i in range(16)]
    seed = run["seed"]

    def pack(lines):
        out = []
        for ((_, animal, _, _, ticks, _), tag), line in zip(
            product(panel, ids), lines, strict=True
        ):
            t, part, *scores = line.split()
            v = list(map(float, scores))
            if (
                int(t) != ticks
                or part != tag
                or len(v) != len(code.vocab)
                or not all(map(math.isfinite, v))
            ):
                raise ValueError("bad clock, cell identity or vocabulary")
            yes, no = cells.output_ids(code, animal)
            high = max((v[k], k) for k in range(len(v)) if k not in (yes, no))
            out.append(p.L.pack(v[yes], v[no], *high))
        return b"".join(out)

    stamp = {"seed": seed, "arm": run["arm"], "sha256": run["final"]}
    if not panel:
        return stamp
    return dict(**stamp, **p.replay([binary, "transfer", f], "".join(v[-1] for v in panel), pack))


def measure(data, spikes, known, root, binary, jobs):
    if not known.get("familiar") or known["scale"] is not None:
        raise ValueError("calibration requires unperturbed familiar words")
    with ThreadPoolExecutor(jobs) as pool:
        fs = [
            pool.submit(collect, run, stim, obs, root, binary)
            for run, stim, obs in zip(data["runs"], spikes["runs"], known["runs"], strict=True)
        ]
        return {"engine": p.w.engines.digest(binary), "runs": [f.result() for f in fs]}


def outcomes(hist, yes, no):
    out = []
    for a, b, v, k in hist:
        if k in (yes, no) or k >= 67 or not all(map(math.isfinite, (a, b, v))):
            raise ValueError("invalid logit or outside winner")
        out.append((max((a, yes), (b, no), (v, k))[1], a - b))
    if len(out) != 4 + 2 * pop.WIDTH:
        raise ValueError("missing single-cell comparison")
    return out


def effects(block, yes, no, slot):
    # First two rows are intact matches and foils. The next two swap the
    # whole internal group. All remaining pairs swap exactly one cell.
    (a, x), (b, y) = block[:2]
    true_pair = a == yes and b == no

    def changes(start):
        (u, z), (v, w) = block[start : start + 2]
        return {
            "delta": ((x - z) + (w - y)) / 2,
            "both": u == no and v == yes,
            "any": u != a or v != b,
            "toward": (x > z and w > y),
        }

    whole = changes(2)
    individual = [changes(4 + i * 2) for i in range(pop.WIDTH)]
    chosen = individual[slot]
    controls = [v for i, v in enumerate(individual) if i != slot]
    return {
        "eligible": true_pair,
        "change": x - y,
        "whole": whole,
        "selected": chosen,
        "others": controls,
    }


def records(run, spikes, known, test, mixed, table, engine):
    seed, t, wait, code = p.settings(run)
    if (t, wait) != (1, 2) or (mixed["seed"], mixed["arm"], mixed["sha256"]) != (
        seed,
        run["arm"],
        run["final"],
    ):
        raise ValueError("mismatched model")
    chosen = selection(run, spikes, known)
    if not chosen:
        if "records" in mixed:
            raise ValueError("extra single-cell test")
        return
    if test["core"] != known["core"] or test["weights"] != known["weights"]:
        raise ValueError("changed internal cells")
    _, _, _, states = pop.recover(run, test, spikes)
    intervals = {k: pop.intervals(g) for k, g in pop.responses(seed, code, states, False).items()}
    reference = rhythm.grid(run, table, engine)
    cases = list(trials(seed, code, chosen))
    scores = p.unpack(mixed, p.L, "".join(v[-1] for v in cases))
    n = 4 + 2 * pop.WIDTH
    counts = Counter()
    for key, animal, q, clock, _, _ in cases:
        yes, no = cells.output_ids(code, animal)
        block = outcomes([next(scores) for _ in range(n)], yes, no)
        if any(
            out != (reference[j][clock][0], reference[j][clock][2])
            for j, out in zip((q, q ^ 2), block[:2], strict=True)
        ):
            raise ValueError("unmodified trajectory differs from independent replay")
        probe = chosen[key]
        transfers = pop.margin(probe, intervals[key]) > pop.EPS
        counts[key] += 1
        yield dict(
            seed=seed,
            arm=run["arm"],
            step=key[0],
            pair=key[1:],
            query=q,
            animal=animal,
            transfer=transfers,
            cell=test["core"][probe[0]],
            clock=clock,
            **effects(block, yes, no, probe[0]),
        )
    if counts != Counter({k: 24 for k in chosen}) or next(scores, None) is not None:
        raise ValueError("wrong number of interventions")


def metrics(rows):
    # Count reciprocal effects among otherwise correct decisions.
    # Average the controls within each case so every context gets one vote.
    result = Counter()
    separate = defaultdict(list)
    for x in rows:
        k = x["seed"], x["pair"], x["step"]
        result["n"] += 1
        result["eligible"] += x["eligible"]
        selected = x["selected"]
        others = x["others"]
        result["positive"] += selected["delta"] > 0
        result["top"] += all(selected["delta"] > v["delta"] for v in others)
        result["beats"] += selected["delta"] > median(v["delta"] for v in others)
        separate[k].append(selected["delta"])
        for event in ("toward", "any", "both"):
            if event == "both" and not x["eligible"]:
                continue
            result["cell-" + event] += selected[event]
            result["whole-" + event] += x["whole"][event]
            result["others-" + event] += sum(v[event] for v in others)
    result["groups"] = len(separate)
    result["all-positive"] = sum(min(v) > 0 for v in separate.values())
    result["median"] = median(x["selected"]["delta"] for x in rows) if rows else 0
    return result


def complementary(rows):
    # The second question reverses the match and foil assignments on
    # exactly the same histories. Check both decision directions.
    groups = defaultdict(list)
    for x in rows:
        key = x["arm"], x["seed"], x["step"], x["cell"], x["clock"], x["query"] // 4
        groups[key].append(x)
    for key, pair in groups.items():
        if (
            len(pair) != 2
            or pair[0]["query"] ^ 3 != pair[1]["query"]
            or pair[0]["animal"] != pair[1]["animal"]
        ):
            raise ValueError("unmatched questions")
        eligible = all(x["eligible"] for x in pair)
        yield (
            key,
            eligible,
            all(x["selected"]["both"] for x in pair),
            all(x["whole"]["both"] for x in pair),
            all(x["selected"]["delta"] > 0 for x in pair),
        )


def switches(rows):
    hits = [x for x in rows if x["eligible"] and x["selected"]["both"]]
    print("both by seed and cell", Counter((v["seed"], v["cell"]) for v in hits))
    print(
        "pairs",
        len({(v["seed"], v["pair"]) for v in hits}),
        "single only",
        sum(not v["whole"]["both"] for v in hits),
    )
    groups = list(complementary(rows))
    print(
        "complete",
        len(groups),
        sum(e for _, e, *_ in groups),
        sum(e and u for _, e, u, _, _ in groups),
        sum(e and f for _, e, _, f, _ in groups),
    )
    for seed, cell in sorted({(x["seed"], x["cell"]) for x in hits}):
        for clock in ("all", *CLOCKS):
            sub = [
                x
                for x in rows
                if x["seed"] == seed
                and x["cell"] == cell
                and x["step"] == 24
                and (clock == "all" or x["clock"] == clock)
            ]
            if not sub:
                continue
            groups = list(complementary(sub))
            m = metrics(sub)
            print(
                "request",
                seed,
                cell,
                clock,
                *(
                    m[k]
                    for k in (
                        "n",
                        "eligible",
                        "cell-any",
                        "cell-both",
                        "whole-both",
                        "others-both",
                        "top",
                        "positive",
                        "median",
                    )
                ),
                sum(e for _, e, *_ in groups),
                sum(e and u for _, e, u, _, _ in groups),
                sum(z for *_, z in groups),
            )


def describe(data, spikes, known, test, timing, interventions):
    if (
        data["seeds"] != list(range(16768, 16788))
        or data["arms"] != ["finish", "shuffle"]
        or not known.get("familiar")
        or test.get("familiar", False)
        or known["scale"] is not None
        or test["scale"] is not None
        or known["engine"] != test["engine"]
        or len(interventions["engine"]) != 64
    ):
        raise ValueError("wrong design or population")
    rows = []
    for (s, a), run, pulses, train, new, trial, clock in zip(
        product(data["seeds"], data["arms"]),
        *(v["runs"] for v in (data, spikes, known, test, interventions, timing)),
        strict=True,
    ):
        if (s, a) != (run["seed"], run["arm"]):
            raise ValueError("unpaired graph")
        rows.extend(records(run, pulses, train, new, trial, clock, data["engine"]))
    fields = (
        "groups",
        "n",
        "positive",
        "all-positive",
        "cell-toward",
        "whole-toward",
        "others-toward",
        "top",
        "beats",
        "cell-any",
        "eligible",
        "cell-both",
        "whole-both",
        "others-both",
        "median",
    )
    print("arm group step", *fields)
    for arm in data["arms"]:
        for label in ("all", "transfer", "miss"):
            selected = [
                x
                for x in rows
                if x["arm"] == arm and (label == "all" or x["transfer"] == (label == "transfer"))
            ]
            for step in (0, *pop.STEPS):
                subset = [x for x in selected if not step or x["step"] == step]
                if not subset:
                    continue
                v = metrics(subset)
                print(arm, label, step, *(v[k] for k in fields))
    switches(rows)
    costs = [run["costs"] for run in interventions["runs"] if "costs" in run]
    print(
        "graphs",
        len(costs),
        "process s",
        sum(v["elapsed_s"] for v in costs),
        "cpu s",
        sum(v["cpu_s"] for v in costs),
        "peak KiB",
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
    d, o, k, n, t = [
        r.read(folder / (item + ".json.gz"))
        for item in (
            "suffix-check",
            "order-spacing",
            "suffix-check-population-known",
            "suffix-check-population",
            "rhythm",
        )
    ]
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, measure(d, o, k, args.root, args.binary, args.jobs))
    describe(d, o, k, n, t, r.read(args.archive))
