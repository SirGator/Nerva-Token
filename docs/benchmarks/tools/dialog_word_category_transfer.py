"""Decompose the first decision when replacing two cues by learned equivalents."""

import argparse
import base64
import math
import statistics
import struct
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_category_bridge as t
import dialog_word_category_pairs as p
import dialog_word_steps as w
import dialog_word_worlds as u

# Exact f32 logits on the two response ports and the strongest remaining
# port with its index. The latter is required to detect unrelated outputs.
RECORD = struct.Struct("<fffB")
ONE, TWO = (u.ALPHABET.index(x) for x in "12")
OTHER = tuple(i for i in range(len(u.ALPHABET)) if i not in (ONE, TWO))


def square(case, world):
    # Swap cue at position 2 or 6 or both, preserving the target in this world.
    a = case.prompt
    alias = {"X": "MN"[world.index("1")], "Y": "MN"[world.index("2")]}
    if len(a) != 10 or a[2] not in alias or a[6] not in alias:
        raise ValueError("expected baseline query")
    return tuple(
        "".join(alias[c] if i in changed else c for i, c in enumerate(a))
        for changed in ((), (2,), (6,), (2, 6))
    )


def requests(seed, world):
    cases = p.content(seed, world)["K-new"]
    return "".join(
        f"{key.encode().hex()}\t0\tintact\t\n"
        for block in cases
        for q in block
        for key in square(q, world)
    )


def parse(line):
    steps, *logits = line.split()
    z = list(map(float, logits))
    if int(steps) != 12 or len(z) != len(u.ALPHABET) or not all(map(math.isfinite, z)):
        raise ValueError("bad clock or activity")
    other = max(OTHER, key=lambda i: (z[i], i))
    return RECORD.pack(z[ONE], z[TWO], z[other], other)


def measure(binary, path, run):
    arm, seed = run["arm"], run["seed"]
    m = path / arm / str(seed) / "model.nvt"
    digest = w.engines.digest(m)
    if digest != run["final"]:
        raise ValueError("wrong inference graph")
    text = requests(seed, arm[-2:])
    with tempfile.TemporaryFile("w+t") as src, tempfile.TemporaryFile("w+t") as dst:
        src.write(text)
        src.seek(0)
        start = time.monotonic()
        with subprocess.Popen(
            [binary, "timeline", m, "--response-wait", "2"], stdin=src, stdout=dst
        ) as proc:
            stats = w.engines.finish(proc, start)
        dst.seek(0)
        scores = b"".join(parse(line) for line in dst)
    if len(scores) != 4224 * RECORD.size:
        raise ValueError("incomplete replay")
    return {
        "arm": arm,
        "seed": seed,
        "model": digest,
        "inputs": w.sha(text),
        "ports": base64.b64encode(scores).decode(),
        "costs": stats,
    }


def inspect(binary, path, source, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(measure, binary, path, run) for run in source["runs"]]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def margin(row, label, expected):
    a, z, rival, j = row
    if j not in OTHER or not all(map(math.isfinite, (a, z, rival))) or label not in ("1", "2"):
        raise ValueError("bad port record")
    winner = max((a, ONE), (z, TWO), (rival, j))[1]
    if u.ALPHABET[winner] != expected:
        raise ValueError("first character changed during replay")
    return a - z if label == "1" else z - a


def classify(k, l, r0, t0, *, seen_won=True):
    estimate = l + r0 - k
    residual = (k - l) - (r0 - t0)
    if not math.isclose(t0 - estimate, residual, abs_tol=1e-12):
        raise ValueError("mixed difference identity failed")
    d = Counter(n=1, actual=t0 > 0, ties=any(v == 0 for v in (k, l, r0, t0)))
    if seen_won and min(k, l, r0) > 0:
        d["three"] = 1
        d["ok" if t0 > 0 else "miss"] = 1
        d[("pos" if estimate > 0 else "nonpos") + ("_ok" if t0 > 0 else "_miss")] = 1
        if estimate > abs(residual):
            assert t0 > 0
            d["robust"] = 1
    return d, estimate, residual


def verify(source, data):
    if data["version"] != 1:
        raise ValueError("unknown archive")
    rows = defaultdict(Counter)
    samples = defaultdict(list)
    for (arm, seed, world), record, run in zip(
        product(t.PLAN, b.SEEDS, u.WORLDS), data["runs"], source["runs"], strict=True
    ):
        if (
            record["arm"] != arm + "-" + world
            or record["seed"] != seed
            or record["model"] != run["final"]
        ):
            raise ValueError("wrong graph")
        if record["inputs"] != w.sha(requests(seed, world)):
            raise ValueError("unexpected question order")
        groups = p.content(seed, world)
        answers = w.decode(run["observations"][-1], b.questions(p.panel(groups)), u.ALPHABET)
        blob = base64.b64decode(record["ports"], validate=True)
        if len(blob) != 4224 * RECORD.size:
            raise ValueError("incorrect number of observed scores")
        it = RECORD.iter_unpack(blob)
        for group in groups["K-new"]:
            for index, q in enumerate(group):
                names = square(q, world)
                preds = [answers[s][0] for s in names]
                values = [margin(next(it), q.answer[0], pred) for pred in preds]
                first_three = all(x == q.answer[0] for x in preds[:3])
                stats, estimate, residual = classify(*values, seen_won=first_three)
                # The mathematical contrast has one fixed rival, but the
                # actual winner is selected from the entire vocabulary.
                stats["full"] = int(preds[3] == q.answer[0])
                stats["other"] = int(preds[3] not in "12")
                stats["hidden_loss"] = int(stats["ok"] and not stats["full"])
                stats["later_loss"] = int(
                    stats["three"] and stats["full"] and answers[names[3]] != q.answer
                )
                side = (
                    "equal" if index not in range(2, 6) else ("left" if index % 2 == 0 else "right")
                )
                for k in ("all", side):
                    rows[arm, k].update(stats)
                    if stats["three"]:
                        samples[arm, k].append((estimate, residual, values[-1]))
    return rows, samples


def describe(source, data):
    scores, values = verify(source, data)
    print(
        "arm subset n T ties three success miss positive_success positive_miss nonpositive_success nonpositive_miss robust full other hidden_loss later_loss, median estimate residual T"
    )
    for (arm, k), row in scores.items():
        table = values[arm, k]
        med = [round(statistics.median(col), 5) for col in zip(*table, strict=True)]
        print(
            arm,
            k,
            *(
                row[j]
                for j in (
                    "n",
                    "actual",
                    "ties",
                    "three",
                    "ok",
                    "miss",
                    "pos_ok",
                    "pos_miss",
                    "nonpos_ok",
                    "nonpos_miss",
                    "robust",
                    "full",
                    "other",
                    "hidden_loss",
                    "later_loss",
                )
            ),
            *med,
        )
    print(
        "cpu,KiB",
        round(sum(run["costs"]["cpu_s"] for run in data["runs"]), 3),
        max(run["costs"]["peak_rss_kib"] for run in data["runs"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    src = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, inspect(args.binary, args.root, src, args.jobs))
    describe(src, r.read(args.archive))
