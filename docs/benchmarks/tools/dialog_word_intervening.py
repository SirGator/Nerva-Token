"""Measure distractors and multiple decisions on the same uninterrupted trajectory."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_delay_full as x

d, r, w = x.d, x.r, x.w
LETTERS = "ABCDEF"
DURATIONS = (8, 32, 64)
TIMES = ("early", "middle", "late")
REST = (0, 8, 64)


def line(q, wait=0, *extras):
    left, right = q.prompt.split("?")
    return (
        "\t".join(
            (
                left.encode().hex(),
                str(wait),
                "intact",
                ("?" + right).encode().hex(),
                "generate=2",
                *extras,
            )
        )
        + "\n"
    )


def distractors(seed):
    groups = d.e.panel(seed)["novel"]
    qs = d.b.questions({"novel": groups})
    for n in DURATIONS:
        for q in qs:
            yield (n, "quiet", ""), q, 7 + n, line(q, n)
        for label, at in zip(TIMES, (0, n // 2, n - 1), strict=True):
            for token, q in product(LETTERS + "|", qs):
                pulse = f"stimulus={token.encode().hex()}/{n - at - 1}"
                yield (n, label, token), q, 7 + n, line(q, at, pulse)
    for start, q in product((1, 2, 4, 8), qs):
        yield (start, "onset", ""), q, 7 + start, line(q, 0, f"onset={start}")


def previous(seed):
    groups = d.e.panel(seed)
    qs = d.b.questions({"novel": groups["novel"]})
    known = [g[0].prompt[:2] for g in groups["train"]]
    for q in qs:
        yield ("fresh", 0, ""), q, 7, line(q)
    for n in REST:
        for q in qs:
            yield ("quiet", n, ""), q, 16 + n, line(q, 0, f"onset={9 + n}")
        for a, same in product(known, (True, False)):
            first = d.e.example(a, a if same else a[::-1])
            for q in qs:
                yield ("prime", n, first.prompt), first, 7, line(first)
                yield ("second", n, first.prompt), q, 16 + n, line(q, 0, f"onset={n}", "carry")


EXPERIMENTS = {"distractors": distractors, "previous": previous}


def select(data):
    runs = [v for v in data["runs"] if v["arm"] == "wide-r10"]
    if tuple(v["seed"] for v in runs) != tuple(x.SEEDS):
        raise ValueError("unmatched independent starts")
    return runs


def one(run, root, binary):
    s = run["seed"]
    path = root / run["arm"] / str(s) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("wrong checkpoint")
    pending = {"seed": s, "sha256": run["final"]}

    def execute(rows):
        def pack(stream):
            data = bytearray()
            for (_, _, clock, _), reply in zip(rows, stream, strict=True):
                step, *ids = map(int, reply.split())
                if (
                    step != clock
                    or len(ids) != 2
                    or any(i not in range(len(w.SYMBOLS)) for i in ids)
                ):
                    raise ValueError("mismatched timeline or output width")
                data.extend(d.PAIR.pack(*ids))
            return bytes(data)

        return d.paths.replay(
            [binary, "timeline", path, "--response-wait", "2"],
            "".join(row[-1] for row in rows),
            pack,
        )

    for name, panel in EXPERIMENTS.items():
        pending[name] = execute(list(panel(s)))
    return pending


def measure(data, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(one, v, root, binary) for v in select(data)]
        return {"engine": w.engines.digest(binary), "runs": [f.result() for f in fs]}


def recover(run, obs):
    s = run["seed"]
    if (s, run["final"]) != (obs["seed"], obs["sha256"]):
        raise ValueError("wrong graph or seed")
    groups = d.e.panel(s)
    baseline = w.decode(run["observations"][-1], d.b.questions(groups))
    expected = x.o.grid(run, run["grid"], (0,), x.TIMES)
    answers = {}
    costs = []
    for name, panel in EXPERIMENTS.items():
        entries = list(panel(s))
        costs.append(obs[name]["costs"])
        vals = d.paths.unpack(obs[name], d.PAIR, "".join(row[-1] for row in entries))
        for (k, q, _, _), ids in zip(entries, vals, strict=True):
            if any(i >= len(w.SYMBOLS) for i in ids):
                raise ValueError("unrecognized output")
            answer = "".join(w.SYMBOLS[i] for i in ids)
            if k[0] in ("fresh", "prime") and baseline[q.prompt] != answer:
                raise ValueError("free generation changed")
            if k[0] != "prime":
                rows = answers.setdefault(k, {})
                if q.prompt in rows:
                    raise ValueError("duplicate comparison")
                rows[q.prompt] = answer
    good = {}
    stats = Counter()
    for k, y in answers.items():
        if len(y) != 144:
            raise ValueError("incomplete question panel")
        good[k], counts = d.assess(groups["novel"], y)
        if k[0] in ("fresh", "quiet", "second"):
            stats[k[0], k[1], "same"] += counts["same"]
            stats[k[0], k[1], "reversal"] += counts["reversal"]
            stats[k[0], k[1], "first"] += counts["first"]
            for prompt, answer in y.items():
                stats[k[0], k[1], "emitted", answer] += 1
                target = d.e.example(*prompt.split("?")).answer
                if target == "2.":
                    stats[k[0], k[1], "different"] += answer == target
                stats[k[0], k[1], "dot"] += answer.endswith(".")
    for n in DURATIONS:
        if good[n, "quiet", ""] != expected[0, n]:
            raise ValueError("mismatched silence condition")
    return good, costs, stats


def exposure(seed, scores):
    rows = d.e.panel(seed)
    words = [g[0].prompt[:2] for g in rows["novel"]]
    known = [g[0].prompt[:2] for g in rows["train"]]
    c = Counter()
    for n in DURATIONS:
        silent = scores[n, "quiet", ""]
        for pos in TIMES:
            for a in words:
                absent = set(LETTERS) - set(a)
                checks = {
                    "first": a[0],
                    "second": a[1],
                    "other": absent,
                    "marker": "|",
                    "any": LETTERS,
                }
                for label, which in checks.items():
                    ok = all(a in scores[n, pos, t] for t in which)
                    c[n, pos, label] += ok
                    c[n, pos, label, "retained"] += ok and a in silent
                c[n, pos, "other-total"] += sum(a in scores[n, pos, t] for t in absent)
            c[n, pos, "quiet"] = len(silent)
    for i in (1, 2, 4, 8):
        c["onset", i] = len(scores[i, "onset", ""])
    for n in REST:
        c[n, "quiet"] = len(scores["quiet", n, ""])
        c[n, "fresh"] = len(scores["fresh", 0, ""])
        for equal in (True, False):
            sets = [
                scores["second", n, d.e.example(a, a if equal else a[::-1]).prompt] for a in known
            ]
            c[n, equal, "all"] = len(set.intersection(*sets))
            c[n, equal, "total"] = sum(map(len, sets))
    return c


def describe(data, archive):
    if len(archive["engine"]) != 64:
        raise ValueError("missing replay engine")
    totals = Counter()
    costs = []
    for run, obs in zip(select(data), archive["runs"], strict=True):
        scores, usage, stats = recover(run, obs)
        totals.update(stats)
        totals.update(exposure(run["seed"], scores))
        costs.extend(usage)
    print("onset", *(totals["onset", v] for v in (1, 2, 4, 8)))
    names = ("first", "second", "other", "marker", "any")
    print("duration location quiet", *names, "other-total retained", *names)
    for n, pos in product(DURATIONS, TIMES):
        print(
            n,
            pos,
            *(totals[n, pos, k] for k in ("quiet", *names, "other-total")),
            *(totals[n, pos, k, "retained"] for k in names),
        )
    print("rest fresh quiet primed-match all primed-different all")
    for n in REST:
        print(
            n,
            totals[n, "fresh"],
            totals[n, "quiet"],
            *(totals[n, eq, k] for eq, k in product((True, False), ("total", "all"))),
        )
    print("source delay same different reversal first dot")
    for mode in ("fresh", "quiet", "second"):
        for n in REST if mode != "fresh" else (0,):
            print(
                mode,
                n,
                *(
                    totals[mode, n, item]
                    for item in ("same", "different", "reversal", "first", "dot")
                ),
            )
            print(
                "output",
                sorted((k[-1], v) for k, v in totals.items() if k[:3] == (mode, n, "emitted")),
            )
    print("cpu,KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    base = r.read(v.archive.with_name("delay-full.json.gz"))
    if v.root:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, measure(base, v.root, v.binary, v.jobs))
    describe(base, r.read(v.archive))
