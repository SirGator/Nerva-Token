"""Variable silent sample–comparison intervals, with autonomous, two-token responses."""

import argparse
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_order_check as check
import dialog_word_order_paths as paths

b, w, r, e = check.b, check.w, check.r, check.v.e
DELAYS = (*range(9), 12, 16, 24, 32, 64)
CUTS = ("intact", "traces", "cells", "empty")
PAIR = struct.Struct("<BB")


def requests(groups):
    qs = b.questions({"novel": groups})
    for n, cut, q in product(DELAYS, CUTS, qs):
        sample, cue = q.prompt.split("?")
        if len(sample) != 2 or len(cue) != 2:
            raise ValueError("two letters per name required")
        row = f"{sample.encode().hex()}\t{n}\t{cut}\t{('?' + cue).encode().hex()}\tgenerate=2\n"
        yield n, cut, q, row


def measure(run, root, binary):
    seed = run["seed"]
    path = root / run["arm"] / str(seed) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("wrong frozen graph")
    cases = list(requests(e.panel(seed)["novel"]))

    def pack(stream):
        data = bytearray()
        for (n, _, q, _), line in zip(cases, stream, strict=True):
            ticks, *ids = map(int, line.split())
            if (
                ticks != len(q.prompt) + 2 + n
                or len(ids) != 2
                or any(i not in range(len(w.SYMBOLS)) for i in ids)
            ):
                raise ValueError("wrong sample delay or generated token")
            data.extend(PAIR.pack(*ids))
        return bytes(data)

    outcome = paths.replay(
        [binary, "timeline", path, "--response-wait", "2"], "".join(k[-1] for k in cases), pack
    )
    return dict(arm=run["arm"], seed=seed, sha256=run["final"], **outcome)


def old(source):
    runs = [x for x in source["runs"] if x["arm"] == "A"]
    return {"version": source["version"], "engine": source["engine"], "runs": runs}


def frozen(source, root, binary, jobs):
    runs = old(source)["runs"]
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(measure, x, root, binary) for x in runs]
        return {"engine": w.engines.digest(binary), "runs": [f.result() for f in fs]}


def assess(groups, answers, *, first_only=False):
    good = set()
    stats = Counter()
    for i, group in enumerate(groups):
        matched = group[i]
        a = matched.prompt.split("?")[0]
        if matched != e.example(a, a) or len(group) != len(groups):
            raise ValueError("incomplete sample panel")
        equal = answers[matched.prompt] == matched.answer
        stats["same"] += equal
        stats["reversal"] += equal and answers[e.example(a, a[::-1]).prompt] == "2."
        first = all(answers[q.prompt][0] == q.answer[0] for q in group)
        full = all(answers[q.prompt] == q.answer for q in group)
        stats["first"] += first
        stats["complete"] += full
        if full or (first_only and first):
            good.add(a)
    stats["reciprocal"] = sum(name[::-1] in good for name in good) // 2
    stats["incoming"] = sum(
        all(answers[q.prompt] == q.answer for q in column) for column in zip(*groups, strict=True)
    )
    stats["double-dot"] = sum(text == ".." for text in answers.values())
    stats["first-dot"] = sum(text.startswith(".") for text in answers.values())
    return good, stats


def outcomes(run, obs, groups, *, first_only=False):
    if (obs["seed"], obs["arm"], obs["sha256"]) != (run["seed"], run["arm"], run["final"]):
        raise ValueError("wrong timing record")
    qs = b.questions(groups)
    original = w.decode(run["observations"][-1], qs)
    cases = list(requests(groups["novel"]))
    results = paths.unpack(obs, PAIR, "".join(k[-1] for k in cases))
    outputs = {}
    for (n, cut, q, _), ids in zip(cases, results, strict=True):
        if any(i >= len(w.SYMBOLS) for i in ids):
            raise ValueError("unknown answer")
        text = "".join(w.SYMBOLS[i] for i in ids)
        if n == 0 and cut == "intact" and text != original[q.prompt]:
            raise ValueError("standard generation was not reproduced")
        outputs.setdefault((n, cut), {})[q.prompt] = text
    for (n, cut), y in outputs.items():
        if len(y) != 144:
            raise ValueError("incomplete answer panel")
        if cut == "empty":
            # The two-letter cue is identical for a positive and eleven
            # negative cases. With the whole sample cleared, all must agree.
            for key in {q[3:] for q in y}:
                if len({v for k, v in y.items() if k[3:] == key}) != 1:
                    raise ValueError("absent history still changes a decision")
        yield n, cut, *assess(groups["novel"], y, first_only=first_only)


def describe(source, measurements, *, seeds=check.SEEDS, arms=("A",), plan=check.plan):
    if source["version"] != 1 or any(len(m["engine"]) != 64 for m in (source, measurements)):
        raise ValueError("wrong study")
    by = {}
    total = {}
    across = {}
    for (seed, arm), run, obs in zip(
        product(seeds, arms), source["runs"], measurements["runs"], strict=True
    ):
        groups, seq, settings = plan(seed, arm)
        b.check_run(source, run, arm, seed, seq, settings, b.EPOCHS, groups)
        for n, cut, good, metrics in outcomes(run, obs, groups):
            by[seed, arm, n, cut] = good
            total.setdefault((arm, n, cut), Counter()).update(metrics)
        print("complete", seed, arm, *(len(by[seed, arm, n, "intact"]) for n in DELAYS))
    print(
        "arm delay same reversal first intact minus-traces minus-cells reset lost gained reciprocal incoming double-dot first-dot"
    )
    for arm, n in product(arms, DELAYS):
        x = total[arm, n, "intact"]
        print(
            arm,
            n,
            *(x[k] for k in ("same", "reversal", "first")),
            *(total[arm, n, cut]["complete"] for cut in CUTS),
            *(
                sum(len(by[s, arm, a, "intact"] - by[s, arm, b_, "intact"]) for s in seeds)
                for a, b_ in ((0, n), (n, 0))
            ),
            *(x[k] for k in ("reciprocal", "incoming", "double-dot", "first-dot")),
        )
    for arm in arms:
        for until in (2, 4, 8, 16, 64):
            counts = [
                len(set.intersection(*(by[s, arm, n, "intact"] for n in DELAYS if n <= until)))
                for s in seeds
            ]
            across[arm, until] = counts
            print("joint", arm, until, sum(counts), *counts)
    costs = [x["costs"] for x in measurements["runs"]]
    print(
        "trials,cpu,KiB",
        len(costs) * 144 * len(DELAYS) * len(CUTS),
        sum(x["cpu_s"] for x in costs),
        max(x["peak_rss_kib"] for x in costs),
    )
    return by, across


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    a = cli.parse_args()
    base = r.read(a.archive.with_name("order-check.json.gz"))
    if a.root:
        if not a.binary or a.archive.exists():
            cli.error("specify --binary and a new archive")
        r.write(a.archive, frozen(base, a.root, a.binary, a.jobs))
    describe(old(base), r.read(a.archive))
