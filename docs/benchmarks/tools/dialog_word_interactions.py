"""Observe and perturb the decision on held-out assignments without retraining."""

import argparse
import math
import statistics
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_binding_check as check
import dialog_word_steps as w

CUTS = (
    ("intact", 5),
    ("traces", 2),
    ("traces", 4),
    ("traces", 5),
    ("cells", 2),
    ("cells", 4),
    ("cells", 5),
    ("empty", 5),
)


def cuts(arm, epoch):
    return CUTS if arm == "first" and epoch in (2, 4) else CUTS[:1]


def cases(seed):
    return b.panels(seed, "bind")["novel"]


def requests(seed, arm, epoch):
    for (cut, at), group in product(cuts(arm, epoch), cases(seed)):
        for q in group:
            assert len(q.prompt) == 6
            yield f"{q.prompt[:at].encode().hex()}\t0\t{cut}\t{q.prompt[at:].encode().hex()}\n"


def observation(line):
    n, *values = line.split()
    z = list(map(float, values))
    if int(n) != 13 or len(z) != len(w.SYMBOLS) or not all(map(math.isfinite, z)):
        raise ValueError("unexpected clock, number of ports or output activity")
    i = max(range(len(z)), key=lambda k: (z[k], k))
    return [w.SYMBOLS[i], z[w.SYMBOLS.index("1")], z[w.SYMBOLS.index("2")]]


def measure(binary, path, run, epoch):
    arm, seed = run["arm"], run["seed"]
    m = path / arm / str(seed) / f"{epoch}.nvt"
    digest = w.engines.digest(m)
    assert digest == run["observations"][epoch - 1]["sha256"]
    inputs = "".join(requests(seed, arm, epoch))
    with tempfile.TemporaryFile("w+t") as src, tempfile.TemporaryFile("w+t") as dst:
        src.write(inputs)
        src.seek(0)
        start = time.monotonic()
        with subprocess.Popen(
            [binary, "timeline", m, "--response-wait", "1"], stdin=src, stdout=dst
        ) as proc:
            stats = w.engines.finish(proc, start)
        dst.seek(0)
        outputs = [observation(line) for line in dst]
    return {
        "arm": arm,
        "seed": seed,
        "epoch": epoch,
        "model": digest,
        "inputs": w.sha(inputs),
        "outputs": outputs,
        "costs": stats,
    }


def inspect(binary, path, source, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(measure, binary, path, run, i)
            for run in source["runs"]
            for i in range(1, 5)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def interaction(x):
    a, d, e, f = x
    return (a - d) - (e - f)


def evaluate(groups, items):
    scores = Counter()
    diffs = []
    margins = []
    for group, answers in zip(groups, items, strict=True):
        if len(answers) != 8:
            raise ValueError("incomplete group")
        y = []
        z = []
        for q, (symbol, x1, x2) in zip(group, answers, strict=True):
            if (
                symbol not in w.SYMBOLS
                or len(symbol) != 1
                or not math.isfinite(x1 - x2)
                or symbol == "1"
                and x1 <= x2
                or symbol == "2"
                and x2 < x1
            ):
                raise ValueError("inconsistent decision")
            y.append(symbol == q.answer[0])
            z.append(x1 - x2)
            scores["other"] += symbol not in "12"
        delta = interaction(z[2:6])
        margin = min(z[2], -z[3], -z[4], z[5])
        assert delta >= 4 * margin - 1e-8
        if all(y[2:6]):
            assert delta > 0
        scores.update(
            groups=1,
            correct=sum(y),
            full=all(y),
            conflict=sum(y[2:6]),
            equal=sum(y[:2] + y[6:]),
            all_conflict=all(y[2:6]),
            separated=margin > 0,
            positive=delta > 0,
        )
        diffs.append(delta)
        margins.append(margin)
    return scores, diffs, margins


def verify(data, source):
    out = defaultdict(list)
    seq = product(source["runs"], range(1, 5))
    assert [(v["seed"], v["arm"]) for v in source["runs"]] == list(product(check.SEEDS, check.ARMS))
    for (ref, i), rec in zip(seq, data["runs"], strict=True):
        arm, seed = ref["arm"], ref["seed"]
        assert (rec["seed"], rec["arm"], rec["epoch"]) == (seed, arm, i)
        obs = ref["observations"][i - 1]
        assert rec["model"] == obs["sha256"]
        assert rec["inputs"] == w.sha("".join(requests(seed, arm, i)))
        groups = b.panels(seed, "bind")
        baseline = w.decode(obs, b.questions(groups))
        q = list(chain.from_iterable(groups["novel"]))
        values = rec["outputs"]
        assert len(values) == len(q) * len(cuts(arm, i)) and [a[0] for a in values[: len(q)]] == [
            baseline[p.prompt][0] for p in q
        ]
        for k, cut in enumerate(cuts(arm, i)):
            part = values[k * len(q) : (k + 1) * len(q)]
            blocks = [part[j : j + 8] for j in range(0, len(q), 8)]
            info = evaluate(groups["novel"], blocks)
            info[0]["changes"] = sum(
                a[0] != b[0] for a, b in zip(values[: len(q)], part, strict=True)
            )
            out[arm, i, *cut].append(info)
    return out


def describe(data, source):
    print(
        "arm epoch cut position, exact first, all8, conflict, all4, equal, changes, other, positive, separated, median interaction/margin"
    )
    for key, rows in verify(data, source).items():
        s = sum((x[0] for x in rows), Counter())
        print(
            *key,
            *(
                s[k]
                for k in (
                    "correct",
                    "full",
                    "conflict",
                    "all_conflict",
                    "equal",
                    "changes",
                    "other",
                    "positive",
                    "separated",
                )
            ),
            *(round(statistics.median(v for x in rows for v in x[j]), 5) for j in (1, 2)),
        )
    costs = [x["costs"] for x in data["runs"]]
    print(
        sum(len(x["outputs"]) for x in data["runs"]),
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
