"""Does temporal order transfer from isolated receptors to individual internal neurons?"""

import argparse
import math
import struct
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

import dialog_word_order_spacing as spacing

p, r = spacing.p, spacing.r
STEPS = (6, 7, 8, 14, 24)
WIDTH = 32
FMT = struct.Struct("<38f")
GAPS = (3, 4, 5)
EPS = 0.001


def pairs(seed, code, familiar=False):
    train, novel = p.m.words(seed)
    names = train if familiar else novel
    suffixes = {x[2:] for x in novel}
    for a in names:
        b = a[:2] + a[4:] + a[2:4]
        if a < b and a[2:] in suffixes:
            i, j = code.encode("Ein " + a)[-2:]
            if b not in names or code.encode("Ein " + b)[-2:] != [j, i] or i == j:
                raise ValueError("unbalanced syllable pair")
            yield a, b, i, j


def stream(seed, code, familiar=False):
    for step in STEPS:
        for a, b, i, j in pairs(seed, code, familiar):
            for animal in tuple(p.z.CATEGORY) if step >= 14 else (None,):
                for name, gap in product((a, b), GAPS):
                    if step <= 8:
                        text = "Ein " + name + {6: "", 7: " ", 8: " ist"}[step]
                    else:
                        text = p.z.introduce(name, animal) + (
                            p.z.QUERY["value"] if step == 24 else ""
                        )
                    ids = code.encode(text)
                    order = [i, j] if name == a else [j, i]
                    if len(ids) + 1 != step or ids[3:5] != order or {i, j}.intersection(ids[:3]):
                        raise ValueError("unexpected stimulus clock or input encoding")
                    yield step, a, b, i, j, animal, name, gap, text


def requests(rows):
    return "".join(f"{text.encode().hex()}\t{gap}\t0\n" for *_, gap, text in rows)


def read_graph(lines, port_count, width, incoming):
    # The program writes cells in execution order, followed by the static
    # input contacts. Preserve stable identities and exclude output rows.
    cells = {}
    inputs = {}
    outputs = {}
    core = []
    edges = {}
    for line in lines:
        if line.strip() == "--":
            break
        tag, index, attr, value = line.split()
        i = int(index)
        if tag == "cell" and not edges and i not in cells:
            cells[i] = len(cells)
            if attr == "input":
                inputs[int(value)] = i
            elif attr == "output":
                outputs[int(value)] = i
            elif attr == "core" and value == "-":
                core.append(i)
            else:
                raise ValueError("bad group")
        elif tag == "contact":
            key = (i, int(attr))
            if key in edges or key[1] not in core or i not in inputs:
                raise ValueError("wrong or duplicate afferent")
            edges[key] = float(value)
        else:
            raise ValueError("missing cell or duplicate identity")
    else:
        raise ValueError("missing inventory terminator")
    if (
        len(cells) != 2 * port_count + width
        or len(core) != width
        or set(inputs) != set(range(port_count))
        or set(outputs) != set(range(port_count))
        or (incoming is not None and len(edges) != incoming)
        or any(not math.isfinite(w) for w in edges.values())
    ):
        raise ValueError("invalid study graph")
    return cells, inputs, outputs, core, edges


def inventory(lines, ports):
    cells, inputs, _, core, edges = read_graph(lines, 67, WIDTH, 1608)
    select = [cells[inputs[x]] for x in ports] + [cells[x] for x in core]
    weights = [[edges.get((i, n), 0.0) for n in core] for i in ports]
    return core, select, weights


def collect(run, root, binary, scale, familiar=False):
    s, t, wait, code, _, ports = spacing.pulse.pulses(run)
    path = root / run["arm"] / str(s) / "model.nvt"
    if (t, wait) != (1, 2) or p.w.engines.digest(path) != run["final"]:
        raise ValueError("wrong clock or checkpoint")
    rows = list(stream(s, code, familiar))
    info = {}

    def pack(lines):
        core, select, weights = inventory(lines, ports)
        info.update(core=core, weights=weights)
        packed = []
        for row, line in zip(rows, lines, strict=True):
            ticks, *values = line.split()
            if row[0] != int(ticks) or len(values) != 166:
                raise ValueError("bad duration or cell count")
            packed.append(FMT.pack(*(float(values[i]) for i in select)))
        return b"".join(packed)

    args = [binary, "population", path]
    if scale is not None:
        args += ["--probe-write-scale", str(scale)]
    raw = p.replay(args, requests(rows), pack)
    return dict(seed=s, arm=run["arm"], sha256=run["final"], **info, **raw)


def measure(data, root, binary, jobs, scale=None, familiar=False):
    with ThreadPoolExecutor(jobs) as pool:
        results = list(
            pool.map(lambda row: collect(row, root, binary, scale, familiar), data["runs"])
        )
    return {
        "engine": p.w.engines.digest(binary),
        "runs": results,
        "scale": scale,
        "familiar": familiar,
    }


def separation(pos, neg):
    """Signed gap between the two response intervals, zero if they touch or overlap."""
    return max(0.0, min(pos) - max(neg)) - max(0.0, min(neg) - max(pos))


def recover(run, obs, pulses, familiar=False):
    seed, _, _, code, _, ports = spacing.pulse.pulses(run)
    if any(
        (v["seed"], v["arm"], v["sha256"]) != (seed, run["arm"], run["final"])
        for v in (obs, pulses)
    ):
        raise ValueError("wrong final model")
    weights = obs["weights"]
    if (
        len(set(obs["core"])) != WIDTH
        or len(weights) != 6
        or any(len(row) != WIDTH or not all(math.isfinite(x) for x in row) for row in weights)
    ):
        raise ValueError("unmatched inputs or internal cells")
    isolated = list(p.unpack(pulses, spacing.FMT, ""))
    x = {i: val for i, *val in isolated}
    if [v[0] for v in isolated] != ports or not all(
        math.isfinite(z) for v in x.values() for z in v
    ):
        raise ValueError("unmatched isolated pulses")
    rows = list(stream(seed, code, familiar))
    values = p.unpack(obs, FMT, requests(rows))
    states = {}
    for (step, a, b, i, j, animal, name, gap, _), v in zip(rows, values, strict=True):
        if not all(math.isfinite(t) for t in v):
            raise ValueError("nonfinite cell response")
        if step == 6:
            # For AB these are _AB, A_B, AB_ and vice versa for BA.
            u, w = (i, j) if name == a else (j, i)
            if (
                v[ports.index(u)] != x[u][int(gap == 3)]
                or v[ports.index(w)] != x[w][2 - int(gap == 5)]
            ):
                raise ValueError("actual input activity differs from isolated pulse")
        states[step, a, animal, name, gap] = v
    return code, ports, x, states


def afferents(x, y, wx, wy):
    """Test hypothetical static sums at the final receptor time, not live currents."""

    def direction(values):
        a, b, c = values
        if not (a > b > c or a < b < c):
            raise ValueError("the receptor order is not strictly monotone")
        return 1 if a > b else -1

    sign_x = direction(x)
    sign_y = direction(y)
    same = sign_x == sign_y
    delta = min(abs(v[0] - v[1]) for z in (x, y) for v in (z, z[1:]))
    pos = [(x[0], y[1]), (x[0], y[2]), (x[1], y[2])]
    neg = [(x[1], y[0]), (x[2], y[0]), (x[2], y[1])]

    def scores(pairs, g, h):
        return [g * (a - x[1]) + h * (b - y[1]) for a, b in pairs]

    if min(min(scores(pos, sign_x, -sign_y)), -max(scores(neg, sign_x, -sign_y))) < delta - 1e-14:
        raise ValueError("violated bound for signed gains")
    ranks = []
    for g, h in zip(wx, wy, strict=True):
        if not (0 <= g and 0 <= h):
            raise ValueError("expected two excitatory ports")
        gap = abs(separation(scores(pos, g, h), scores(neg, g, h)))
        if (same or min(g, h) == 0) and gap > 0:
            raise ValueError("impossible static separation")
        ranks.append(gap)
    return same, delta, ranks


def responses(seed, code, states, familiar):
    # The sign of a cell's preference must hold for both initial
    # syllables and, when present, both animals, for every gap.
    out = defaultdict(lambda: ([], []))
    for step in STEPS:
        for a, b, i, j in pairs(seed, code, familiar):
            for animal in tuple(p.z.CATEGORY) if step >= 14 else (None,):
                for name, group in zip((a, b), out[step, i, j], strict=True):
                    group.extend(states[step, a, animal, name, gap][6:] for gap in GAPS)
    if len(out) != 12 * len(STEPS) or any(
        len(rows) != (6 if step < 14 else 12)
        for (step, _, _), sides in out.items()
        for rows in sides
    ):
        raise ValueError("incomplete or duplicated word contexts")
    return dict(out)


def intervals(group):
    pos, neg = group
    if not pos or len(pos) != len(neg) or not pos[0]:
        raise ValueError("unbalanced classes")
    return [
        (separation(a, b), min(a), max(a), min(b), max(b))
        for a, b in zip(zip(*pos, strict=True), zip(*neg, strict=True), strict=True)
    ]


def choose(known):
    """Widest signed gap, stable tie break in execution order. Use familiar inputs only."""
    k = max(range(len(known)), key=lambda index: abs(known[index][0]))
    gap, lo, hi, low, high = known[k]
    if abs(gap) <= 2 * EPS:
        return None
    if gap > 0:
        return k, 1, (lo + high) / 2
    return k, -1, (hi + low) / 2


def margin(probe, bands):
    k, sign, z = probe
    _, lo, hi, low, high = bands[k]
    if sign > 0:
        return min(lo - z, z - high)
    return min(low - z, z - hi)


def summarize(run, calibration, novel, spikes, off_calibration, off_novel):
    arm, seed = run["arm"], run["seed"]
    weights = novel["weights"]
    bands = {}
    differences = defaultdict(list)
    live = {}
    for kind, obs, known in (
        ("train", calibration, True),
        ("test", novel, False),
        ("train-off", off_calibration, True),
        ("off", off_novel, False),
    ):
        code, ports, x, states = recover(run, obs, spikes, known)
        if obs["weights"] != weights or obs["core"] != novel["core"]:
            raise ValueError("unmatched cells or afferents")
        if kind in ("train", "test"):
            live[known] = states
        else:
            for (step, a, animal, name, gap), before in live[known].items():
                after = states[step, a, animal, name, gap]
                if before[:6] != after[:6]:
                    raise ValueError("isolated inputs changed under write intervention")
                differences[step].append(
                    max(abs(u - v) for u, v in zip(before[6:], after[6:], strict=True))
                )
        bands[kind] = {
            k: intervals(group) for k, group in responses(seed, code, states, known).items()
        }
    if any(v.keys() != bands["test"].keys() for v in bands.values()):
        raise ValueError("non-overlapping pairs")
    for key, test in bands["test"].items():
        step, i, j = key
        w1, w2 = (weights[ports.index(n)] for n in (i, j))
        same, delta, sums = afferents(x[i], x[j], w1, w2)
        train = bands["train"][key]
        off = bands["off"][key]
        probe = choose(train)
        alt = choose(bands["train-off"][key])
        gap = max(abs(entry[0]) for entry in test)
        cells = sum(abs(entry[0]) > 2 * EPS for entry in test)
        if probe is not None and margin(probe, train) <= EPS:
            raise ValueError("threshold fitted outside calibration interval")
        yield {
            "seed": seed,
            "arm": arm,
            "step": step,
            "i": i,
            "j": j,
            "same": same,
            "delta": delta,
            "both": sum(g * h > 0 for g, h in zip(w1, w2, strict=True)),
            "static": max(sums),
            "any": cells,
            "gap": gap,
            "train": probe is not None,
            "choice": probe,
            "cell": novel["core"][probe[0]] if probe else None,
            "contacts": sum(w[probe[0]] > 0 for w in (w1, w2)) if probe else None,
            "transfer": bool(probe and margin(probe, test) > EPS),
            "off": bool(probe and margin(probe, off) > EPS),
            "off_refit": bool(alt and margin(alt, off) > EPS),
            "differences": differences[step],
            "fitmargin": margin(probe, train) if probe else 0.0,
            "margin": margin(probe, test) if probe else 0.0,
        }


def cases(data, spikes, training, novel, training_off, novel_off):
    arms = tuple(data["arms"])
    seeds = tuple(data["seeds"])
    archives = (training, novel, training_off, novel_off)
    if (
        len({x["engine"] for x in archives}) != 1
        or len(training["engine"]) != 64
        or any(
            a.get("familiar", False) != f or a["scale"] != s
            for a, (f, s) in zip(
                archives, ((True, None), (False, None), (True, 0), (False, 0)), strict=True
            )
        )
    ):
        raise ValueError("unmatched population interventions")
    for (seed, arm), run, stim, known, test, known_off, test_off in zip(
        product(seeds, arms),
        data["runs"],
        spikes["runs"],
        *(x["runs"] for x in archives),
        strict=True,
    ):
        if (seed, arm) != (run["seed"], run["arm"]):
            raise ValueError("changed run order")
        yield from summarize(run, known, test, stim, known_off, test_off)


def report(data, spikes, training, novel, training_off, novel_off):
    obs = (training, novel, training_off, novel_off)
    rows = list(cases(data, spikes, *obs))
    print("minimum signed receptor margin", min(x["delta"] for x in rows))
    print(
        "arm step n same two static any robust-cells calibrated transferred off kept refit same-transferred 0/1/2 median-best"
    )
    for arm, step in product(data["arms"], STEPS):
        group = [x for x in rows if (x["arm"], x["step"]) == (arm, step)]
        valid = [x for x in group if x["transfer"]]
        print(
            arm,
            step,
            len(group),
            sum(x["same"] for x in group),
            sum(x["both"] > 0 for x in group),
            sum(x["static"] > 0 for x in group),
            sum(x["any"] > 0 for x in group),
            sum(x["any"] for x in group),
            sum(x["train"] for x in group),
            len(valid),
            sum(x["off"] for x in group),
            sum(x["off"] for x in valid),
            sum(x["off_refit"] for x in group),
            sum(x["same"] for x in valid),
            *(sum(x["contacts"] == c for x in valid) for c in range(3)),
            f"{median(x['gap'] for x in group):.7f}",
        )
        print(
            "starts",
            len({x["seed"] for x in valid}),
            "step",
            step,
            "cells",
            len({(x["seed"], x["cell"]) for x in valid}),
        )
        diffs = [
            v for samples in {x["seed"]: x["differences"] for x in group}.values() for v in samples
        ]
        print("write-effect", sum(x > 0 for x in diffs), len(diffs), median(diffs), max(diffs))
    records = [v["costs"] for source in obs for v in source["runs"]]
    print(
        "probes",
        len(records),
        "time",
        sum(v["elapsed_s"] for v in records),
        "cpu",
        sum(v["cpu_s"] for v in records),
        "peak",
        max(v["peak_rss_kib"] for v in records),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    src = args.archive
    data = r.read(src / "suffix-check.json.gz")
    spikes = r.read(src / "order-spacing.json.gz")
    if tuple(data["arms"]) != ("finish", "shuffle") or data["seeds"] != list(range(16768, 16788)):
        cli.error("unexpected study population")
    observations = []
    for scale, known in product((None, 0), (True, False)):
        target = src / (
            "suffix-check-population"
            + ("-known" if known else "")
            + ("-off" if scale == 0 else "")
            + ".json.gz"
        )
        if args.root:
            if not args.binary or target.exists():
                cli.error("specify --binary and a fresh destination")
            r.write(target, measure(data, args.root, args.binary, args.jobs, scale, known))
        observations.append(r.read(target))
    report(data, spikes, *observations)
