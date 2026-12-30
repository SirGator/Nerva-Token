"""Test persistence at the first and second unconnected letter receptors."""

import argparse
import csv
import math
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

import dialog_word_delay_check as study
import dialog_word_population as pop

d = study.t.d
w, p, r = d.w, d.paths, d.r
PORTS = w.SYMBOLS[:6]
DURATIONS = d.DELAYS
PHASE = (0, 1, 2)
PULSE = struct.Struct("<5fI")
ACT = struct.Struct("<6f")
ONSET = (0, 1, 2, 4, 8)


def stimuli():
    # For every input cell and phase, two words drive it in either
    # position. Four other words in the battery leave it unstimulated.
    for offset, n, i in product(PHASE, DURATIONS, range(6)):
        a, b = i, (i + 1) % 6
        text = PORTS[a] + PORTS[b]
        gap = "-" if not offset else f"0:{offset}"
        yield offset, n, a, b, f"{text.encode().hex()}\t{gap}\t{n}\n"


def generation(groups):
    qs = d.b.questions({"novel": groups})
    for n, q in product(ONSET, qs):
        yield n, q, f"\t{n}\tintact\t{q.prompt.encode().hex()}\tgenerate=2\n"


def pulse_rows(f):
    rows = list(csv.DictReader(f, delimiter="\t"))
    if len(rows) != 11:
        raise ValueError("unexpected ports")
    data = bytearray()
    for i, rec in enumerate(rows):
        if (int(rec["port"]), int(rec["incoming"]), int(rec["ticks"]), int(rec["quiet"])) != (
            i,
            0,
            1,
            0,
        ):
            raise ValueError("expected independent receptors, one tick per letter")
        if i < 6:
            data.extend(
                PULSE.pack(
                    *(float(rec[k]) for k in ("drive", "memory", "bias", "old", "fresh")),
                    int(rec["id"]),
                )
            )
    return bytes(data)


def sample_rows(f):
    cells, inputs, _, _, _ = pop.read_graph(f, 11, 32, 264)
    if any(inputs[k] != k for k in range(6)):
        raise ValueError("different port identities")
    data = bytearray()
    for (offset, n, *_), line in zip(stimuli(), f, strict=True):
        t, *v = line.split()
        if int(t) != offset + 2 + n or len(v) != 54:
            raise ValueError("wrong probe clock")
        data.extend(ACT.pack(*(float(v[cells[inputs[k]]]) for k in range(6))))
    return bytes(data)


def record(run, root, binary):
    seed = run["seed"]
    path = root / run["arm"] / str(seed) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("wrong graph")
    cases = list(generation(d.e.panel(seed)["novel"]))

    def pack(f):
        vals = bytearray()
        for (n, q, _), line in zip(cases, f, strict=True):
            ticks, *ids = map(int, line.split())
            if (
                ticks != n + len(q.prompt) + 2
                or len(ids) != 2
                or any(i not in range(11) for i in ids)
            ):
                raise ValueError("incorrect timing")
            vals.extend(d.PAIR.pack(*ids))
        return bytes(vals)

    return {
        "seed": seed,
        "arm": run["arm"],
        "sha256": run["final"],
        "pulses": p.replay([binary, "input-pulse", path, "0"], "", pulse_rows),
        "cells": p.replay(
            [binary, "population", path], "".join(s[-1] for s in stimuli()), sample_rows
        ),
        "response": p.replay(
            [binary, "timeline", path, "--response-wait", "2"], "".join(s[-1] for s in cases), pack
        ),
    }


def probe(source, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(record, run, root, binary) for run in source["runs"]]
        return {"engine": w.engines.digest(binary), "runs": [f.result() for f in fs]}


def rows(obs):
    pulse = list(p.unpack(obs["pulses"], PULSE, ""))
    if len(pulse) != 6 or any(
        id_ != j or not all(map(math.isfinite, (m, b, x, y))) or abs(drive - 0.9) > 1e-6
        for j, (drive, m, b, x, y, id_) in enumerate(pulse)
    ):
        raise ValueError("invalid input parameters")
    seq = list(stimuli())
    states = {}
    for (phase, n, a, b, _), v in zip(
        seq, p.unpack(obs["cells"], ACT, "".join(s[-1] for s in seq)), strict=True
    ):
        for i, x in enumerate(v):
            position = 1 if i == a else 2 if i == b else 0
            key = (i, phase, n, position)
            if not -1 <= x <= 1 or states.setdefault(key, x) != x:
                raise ValueError("unrelated inputs changed a receptor state")
    for i, (_, _, _, old, fresh, _) in enumerate(pulse):
        if (old, fresh) != (states[i, 0, 0, 1], states[i, 0, 0, 2]):
            raise ValueError("pulse does not reconstruct the network")
    return pulse, states


def answers(run, obs):
    groups = d.e.panel(run["seed"])
    cases = list(generation(groups["novel"]))
    data = p.unpack(obs["response"], d.PAIR, "".join(s[-1] for s in cases))
    outputs = {}
    for (n, q, _), ids in zip(cases, data, strict=True):
        outputs.setdefault(n, {})[q.prompt] = "".join(w.SYMBOLS[i] for i in ids)
    standard = w.decode(run["observations"][-1], d.b.questions(groups))
    if any(y != standard[q] for q, y in outputs[0].items()):
        raise ValueError("generation control diverged")
    return {n: d.assess(groups["novel"], y)[0] for n, y in outputs.items()}


def persistent(m, b, x, y):
    # The lower interval starts at 0.5. The upper one ends at zero.
    # Require slack in both inequalities before making numeric comparisons.
    return m >= 0 and min(x - 0.5, math.tanh(m * 0.5 + b) - 0.5, -math.tanh(b), -y) > 1e-5


def verify(source, archive):
    if len(archive["engine"]) != 64:
        raise ValueError("missing probe identity")
    table = {}
    for (s, k), run, obs in zip(
        product(study.SEEDS, study.ARMS), source["runs"], archive["runs"], strict=True
    ):
        if (s, k) != (run["seed"], run["arm"]) or (s, k, run["final"]) != (
            obs["seed"],
            obs["arm"],
            obs["sha256"],
        ):
            raise ValueError("wrong endpoint")
        if "--slow-state" in run["settings"] or "--cell-gate" not in run["settings"]:
            raise ValueError("test requires a gated scalar cell")
        pulse, v = rows(obs)
        table[s, k] = (pulse, v, answers(run, obs))
    return table


def describe(source, archive):
    table = verify(source, archive)
    print("arm onset trial_then_all[0 1 2 4 8] stable")
    for k in study.ARMS:
        blocks = [table[s, k] for s in study.SEEDS]
        print(
            k,
            "onset",
            *(sum(len(o[n]) for _, _, o in blocks) for n in ONSET),
            sum(len(set.intersection(*o.values())) for _, _, o in blocks),
        )
        params = [q for u, _, _ in blocks for q in u]
        print(
            k,
            "parameters n median(memory) median(bias) nonnegative_memory negative_bias",
            len(params),
            round(median(q[1] for q in params), 6),
            round(median(q[2] for q in params), 6),
            sum(q[1] >= 0 for q in params),
            sum(q[2] < 0 for q in params),
        )
        for offset in PHASE:
            for pos in (1, 2):
                counts = Counter()
                gaps = {n: [] for n in DURATIONS}
                for ps, v, _ in blocks:
                    for i, (_, m, b, _, _, _) in enumerate(ps):
                        lower = persistent(m, b, v[i, offset, 0, pos], v[i, offset, 0, 0])
                        counts["lower"] += lower
                        for n in DURATIONS:
                            x, y = v[i, offset, n, pos], v[i, offset, n, 0]
                            if lower and (x < 0.5 or y > 0):
                                raise ValueError("empirical trajectory left protected interval")
                            gaps[n].append(abs(x - y))
                            counts[n, "same"] += x == y
                            counts[n, "large"] += abs(x - y) >= 0.5
                print(k, offset, pos, "lower", counts["lower"])
                for n in (0, 2, 8, 12, 16, 32, 64):
                    print(
                        k,
                        offset,
                        pos,
                        n,
                        counts[n, "same"],
                        counts[n, "large"],
                        f"{median(gaps[n]):.6g}",
                    )
    for key in ("pulses", "cells", "response"):
        costs = [b[key]["costs"] for b in archive["runs"]]
        print(
            "cost cpu,KiB",
            key,
            sum(c["cpu_s"] for c in costs),
            max(c["peak_rss_kib"] for c in costs),
        )
    return table


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    a = cli.parse_args()
    base = r.read(a.archive.with_name("delay-check.json.gz"))
    if a.root:
        if not a.binary or a.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(a.archive, probe(base, a.root, a.binary, a.jobs))
    describe(base, r.read(a.archive))
