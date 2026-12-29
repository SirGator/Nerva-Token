"""Do order reversals collapse to identical neural states before a common question?"""

import argparse
import math
import statistics
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_names as n
import dialog_word_steps as w

ARMS = ("normal", "contrast", "shuffled", "locate")
EPOCHS = (2, 4)


def pairs(seed):
    for a, z in combinations(n.names(seed, r.HELD), 2):
        for i, j in ("12", "21"):
            x = a + i + "|" + z + j + "?"
            y = z + i + "|" + a + j + "?"
            for k in (2, 4, 8):
                yield a, z, x[:k], y[:k], 0
            for q in (a, z):
                yield a, z, x + q, y + q, 1


def requests(seed):
    return "".join(
        f"{p.encode().hex()}\t{q.encode().hex()}\t{wait}\n" for _, _, p, q, wait in pairs(seed)
    )


def parse(seed, lines):
    rows = []
    for (_, _, x, y, wait), line in zip(pairs(seed), lines, strict=True):
        tick, *v = line.split()
        if (
            len(x) != len(y)
            or len(v) != 8
            or int(tick) != len(x) * 2 + wait
            or list(map(int, v[::2])) != [11, 32, 11, 945]
        ):
            raise ValueError("unexpected question, elapsed time or graph")
        r = list(map(float, v[1::2]))
        if not all(math.isfinite(x) and x >= 0 for x in r):
            raise ValueError("nonfinite or negative distance")
        rows.append(r)
    return rows


def measure(binary, path, run, epoch):
    arm, seed = run["arm"], run["seed"]
    m = path / arm / str(seed) / f"{epoch}.nvt"
    digest = w.engines.digest(m)
    assert digest == run["observations"][epoch - 1]["sha256"]
    inputs = requests(seed)
    with tempfile.TemporaryFile("w+t") as src, tempfile.TemporaryFile("w+t") as dst:
        src.write(inputs)
        src.seek(0)
        start = time.monotonic()
        with subprocess.Popen([binary, "separation", m], stdin=src, stdout=dst) as proc:
            stats = w.engines.finish(proc, start)
        dst.seek(0)
        values = parse(seed, dst)
    return {
        "arm": arm,
        "seed": seed,
        "epoch": epoch,
        "model": digest,
        "inputs": w.sha(inputs),
        "distances": values,
        "costs": stats,
    }


def inspect(binary, path, source, jobs):
    index = {(v["arm"], v["seed"]): v for v in source["runs"]}
    with ThreadPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(measure, binary, path, index[a, s], i)
            for a, s, i in product(ARMS, b.SEEDS, EPOCHS)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data, source):
    out = defaultdict(list)
    refs = {(v["arm"], v["seed"]): v for v in source["runs"]}
    for (arm, seed, i), rec in zip(product(ARMS, b.SEEDS, EPOCHS), data["runs"], strict=True):
        assert (rec["seed"], rec["arm"], rec["epoch"]) == (seed, arm, i)
        obs = refs[arm, seed]["observations"][i - 1]
        assert rec["model"] == obs["sha256"]
        assert rec["inputs"] == w.sha(requests(seed))
        groups = n.panels(seed, arm)
        questions = b.questions(groups)
        labels = {q.prompt: q.answer for q in questions}
        y = w.decode(obs, questions)
        for (u, v, p, q, wait), rms in zip(pairs(seed), rec["distances"], strict=True):
            assert len(rms) == 4 and all(math.isfinite(x) and x >= 0 for x in rms)
            same, correct = None, None
            if wait:
                assert labels[p] != labels[q] and p[-2:] == q[-2:]
                same = y[p][0] == y[q][0]
                correct = y[p] == labels[p] and y[q] == labels[q]
            out[arm, i, n.relation(u, v), 2 * len(p) + wait].append((rms, same, correct))
    return out


def describe(data, source):
    print(
        "arm epoch category, n, zero core before query, same first response, both exact, median core 4/8/16/21, output and trace at 16"
    )
    table = verify(data, source)
    for arm, i, cat in product(ARMS, EPOCHS, ("reverse", "same-first", "same-last", "different")):
        groups = {t: table[arm, i, cat, t] for t in (4, 8, 16, 21)}

        def med(t, j, groups=groups):
            return round(statistics.median(d[j] for d, _, _ in groups[t]), 7)

        print(
            arm,
            i,
            cat,
            len(groups[21]),
            sum(x[0][1] == 0 for x in groups[16]),
            sum(x[1] for x in groups[21]),
            sum(x[2] for x in groups[21]),
            *(med(t, 1) for t in groups),
            med(16, 2),
            med(16, 3),
        )
    costs = [x["costs"] for x in data["runs"]]
    print(
        sum(len(x["distances"]) for x in data["runs"]),
        round(sum(x["cpu_s"] for x in costs), 3),
        max(x["peak_rss_kib"] for x in costs),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    ref = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = inspect(args.binary, args.root, ref, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive), ref)
