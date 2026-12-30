"""Replay the second digit at one fixed clock under all ten prefix stimuli and silence."""

import argparse
import base64
import math
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from statistics import median

import dialog_word_order_paths as paths
import dialog_word_serial_digits as d

w, r = d.w, d.t.r
BASE = d.t.BASE.with_name("serial-digits.json.gz")
# Ticks 13, 14 and 15, with two flags recording exact output-vector equality.
# Eleven winners at tick 16 (silence first), then the two margins z_2 - z_1
# after silence and after receiving the correct first digit.
ROW = struct.Struct("<16Bff")
EVENTS = (None, *range(10))


def request(prompt, delta, event):
    if event is None:
        return f"{prompt.encode().hex()}\t{d.WAIT + delta}\tintact\t\n"
    return (
        f"{prompt.encode().hex()}\t{d.WAIT}\tintact\t\t"
        f"stimulus={str(event).encode().hex()}/{delta - 1}\n"
    )


def probes(q):
    first = int(q.prompt[0])
    yield 13, request(q.prompt, 0, None)
    for delta in (1, 2):
        for event in (None, first):
            yield 13 + delta, request(q.prompt, delta, event)
    for event in EVENTS:
        yield 16, request(q.prompt, 3, event)


def stimuli(questions):
    return "".join(cmd for q in questions for _, cmd in probes(q))


def winner(z):
    return max(range(len(z)), key=lambda j: (z[j], j))


def pack(lines, questions):
    out = bytearray()
    src = iter(lines)
    for q in questions:
        group = islice(src, 16)
        a, b = map(int, q.prompt[:2])
        scores = []
        for (t, _), line in zip(probes(q), group, strict=True):
            tick, *ports = line.split()
            z = tuple(map(float, ports))
            if int(tick) != t or len(z) != len(d.SYMBOLS) or not all(map(math.isfinite, z)):
                raise ValueError("unmatched clock or invalid outputs")
            scores.append(z)
        out.extend(
            ROW.pack(
                *map(winner, (scores[0], scores[1], scores[3])),
                scores[1] == scores[2],
                scores[3] == scores[4],
                *map(winner, scores[5:]),
                *(z[b] - z[a] for z in (scores[5], scores[6 + a])),
            )
        )
    if next(src, None) is not None:
        raise ValueError("unexpected extra response")
    return bytes(out)


def items(seed):
    return [q for (q,) in d.panel(seed)["novel"]]


def measure(run, root, engine):
    seed = run["seed"]
    model = root / "swap" / str(seed) / "model.nvt"
    if w.engines.digest(model) != run["final"]:
        raise ValueError("different frozen graph")
    queries = items(seed)
    obs = paths.replay([engine, "timeline", model], stimuli(queries), lambda s: pack(s, queries))
    return dict(seed=seed, model=run["final"], **obs)


def count(queries, outputs, raw):
    z = Counter()
    diffs = []
    for q, row in zip(queries, ROW.iter_unpack(raw), strict=True):
        first, middle1, middle2, eq1, eq2, quiet, *others = row
        events, (gap0, gap1) = others[:10], others[10:]
        a, b = map(int, q.prompt[:2])
        normal = events[a]
        if (
            max(first, middle1, middle2, quiet, *events) >= len(d.SYMBOLS)
            or max(eq1, eq2) > 1
            or not math.isfinite(gap0 + gap1)
            or (a == b and (gap0 or gap1))
            or any(
                (u == a and g > 0) or (u == b and g < 0) for u, g in ((normal, gap1), (quiet, gap0))
            )
        ):
            raise ValueError("inconsistent observation")
        free = outputs[q.prompt]
        if first != d.SYMBOLS.index(free[0]) or (first == a and normal != d.SYMBOLS.index(free[1])):
            raise ValueError("mismatch with free generation")
        z["n"] += 1
        z["equal14"] += eq1
        z["equal15"] += eq2
        if first != a:
            continue
        if a == b:
            z["want_repeat"] += 1
            z["repeat_correct"] += normal == b
            z["repeat_quiet"] += quiet == b
        if len(set(q.prompt[:4])) != 4:
            continue
        z["reached"] += 1
        z["right"] += normal == b
        z["quiet"] += quiet == b
        z["lost"] += normal == b and quiet != b
        z["gained"] += normal != b and quiet == b
        z["repeated"] += normal == a
        z["quiet_repeated"] += quiet == a
        z["fixed_repeat"] += normal == a and quiet == b
        z["persist"] += normal == middle2 == middle1 == a
        z["both_repeat"] += normal == quiet == a
        z["rescued_by_feedback"] += quiet == a and normal == b
        z["higher"] += gap0 > gap1
        z["lower"] += gap0 < gap1
        diffs.append(gap0 - gap1)
        for t, u in ((14, middle1), (15, middle2)):
            z[t, "repeat"] += u == a
            z[t, "right"] += u == b
        for digit, token in enumerate(events):
            if str(digit) in q.prompt:
                continue
            z["absent"] += 1
            z["absent_correct"] += token == b
            z["absent_own"] += digit == token
    return z, diffs


def benefit(rows):
    changes = [r["quiet"] - r["right"] for r in rows]
    return len(changes) == 4 and sum(changes) >= 351 and sum(x > 0 for x in changes) >= 3


def report(trials, runs):
    rows = []
    shifts = []
    for obs, run in zip(trials, runs, strict=True):
        seed = run["seed"]
        qs = items(seed)
        if (
            obs["inputs"] != w.sha(stimuli(qs))
            or obs["seed"] != seed
            or obs["model"] != run["final"]
            or run["settings"] != d.settings(seed, "swap")
        ):
            raise ValueError("mismatched study")
        y = w.decode(run["observations"][-1], d.b.questions(d.panel(seed)), d.SYMBOLS)
        stats, changes = count(qs, y, base64.b64decode(obs["records"], validate=True))
        print(
            seed,
            *[stats[k] for k in ("reached", "right", "quiet", "lost", "gained", "fixed_repeat")],
        )
        rows.append(stats)
        shifts.extend(changes)
    stats = sum(rows, Counter())
    if (stats["n"], stats["reached"], stats["repeated"], stats["absent"]) != (
        8000,
        3508,
        1221,
        21048,
    ):
        raise ValueError("unexpected coverage")
    print(stats)
    print("quiet minus normal median", median(shifts), "goal", benefit(rows))
    print(
        "seconds CPU KiB",
        *[sum(t["costs"][k] for t in trials) for k in ("elapsed_s", "cpu_s")],
        max(t["costs"]["peak_rss_kib"] for t in trials),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    base = r.read(BASE)
    runs = [v for v in base["runs"] if v["arm"] == "swap"]
    if [v["seed"] for v in runs] != list(d.SEEDS):
        raise ValueError("unexpected grid")
    if args.root:
        if (
            not args.binary
            or w.engines.digest(args.binary) != base["engine"]
            or args.archive.exists()
        ):
            cli.error("specify original --binary and a fresh destination")
        with ThreadPoolExecutor(args.jobs) as pool:
            r.write(
                args.archive, list(pool.map(lambda u: measure(u, args.root, args.binary), runs))
            )
    report(r.read(args.archive), runs)
