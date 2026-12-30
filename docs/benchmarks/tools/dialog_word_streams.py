"""Free comparison streams with position-wise balanced answers and foil coverage."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_turns as x

z, d, w, r = x.z, x.d, x.w, x.r
HEIGHT = 288
LENGTH = 32
SAMPLES = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32)


def columns(seed, length=LENGTH):
    # Every name has 12 matches, 11 distinct foils and one extra reversal.
    # Each position has the same exact composition. Order is independent
    # of the preceding answer, including in case of an earlier mistake.
    pool = []
    for group in d.e.panel(seed)["novel"]:
        name = group[0].prompt[:2]
        pool.extend(group)
        pool.extend([d.e.example(name, name)] * 11)
        pool.append(d.e.example(name, name[::-1]))
    if len(pool) != HEIGHT or length < 1:
        raise ValueError("incomplete stream")
    for j in range(length):
        yield w.arrange(pool, seed, f"comparison-stream/{j}")


def samples(seed, length=LENGTH):
    return list(zip(*columns(seed, length), strict=True))


def requests(seed, rest, length=LENGTH):
    return "".join(
        z.line(q, 0, *((f"onset={rest}", "carry") if j else ()))
        for stream in samples(seed, length)
        for j, q in enumerate(stream)
    )


def measure(run, root, binary, rest=0, length=LENGTH):
    path = root / run["arm"] / str(run["seed"]) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("wrong checkpoint")
    opts = run["settings"]
    ticks = int(opts[5])
    wait = int(opts[opts.index("--response-wait") + 1])

    def pack(stream):
        data = bytearray()
        for i, line in enumerate(stream):
            step, *ids = map(int, line.split())
            clock = 5 * ticks + wait + (i % length) * (7 * ticks + wait + rest)
            if step != clock or len(ids) != 2 or not all(k in range(len(w.SYMBOLS)) for k in ids):
                raise ValueError("unexpected stream clock")
            data.extend(d.PAIR.pack(*ids))
        if len(data) != HEIGHT * length * 2:
            raise ValueError("missing output")
        return bytes(data)

    outcome = d.paths.replay(
        [binary, "timeline", path, "--response-wait", str(wait)],
        requests(run["seed"], rest, length),
        pack,
    )
    return dict(
        seed=run["seed"], arm=run["arm"], sha256=run["final"], rest=rest, length=length, **outcome
    )


def grouped(source, root, binary, jobs, rests=(0,), length=LENGTH):
    with ThreadPoolExecutor(jobs) as pool:
        fs = [
            pool.submit(measure, v, root, binary, n, length)
            for v, n in product(source["runs"], rests)
        ]
        return {"engine": w.engines.digest(binary), "runs": [f.result() for f in fs]}


def outcomes(questions, replies, baseline):
    c = Counter()
    for stream, y in zip(questions, replies, strict=True):
        if baseline[stream[0].prompt] != y[0]:
            raise ValueError("different initial answer")
        complete = True
        prior_correct = None
        for j, (q, ans) in enumerate(zip(stream, y, strict=True), start=1):
            good = q.answer == ans
            complete &= good
            c["correct", j] += good
            c["complete", j] += complete
            c["same", j] += good and q.answer == "1."
            c["different", j] += good and q.answer == "2."
            c["dots", j] += ans == ".."
            c["same-as-start", j] += ans == baseline[q.prompt]
            c["reversal", j] += good and q.prompt[:2] == q.prompt[-2:][::-1]
            if j > 1:
                last = stream[j - 2]
                relation = "repeat" if last.prompt[-2:] == q.prompt[:2] else "changed"
                c[relation, "n"] += 1
                c[relation, "new"] += good and baseline[q.prompt] != q.answer
                c[relation, "lost"] += not good and baseline[q.prompt] == q.answer
                c[relation, "ok"] += good
                c["after", prior_correct] += 1
                c["error", prior_correct] += not good
            prior_correct = good
    return c


def recover(run, obs, rest, length):
    seed = run["seed"]
    if (obs["seed"], obs["arm"], obs["sha256"], obs["rest"], obs["length"]) != (
        seed,
        run["arm"],
        run["final"],
        rest,
        length,
    ):
        raise ValueError("mismatched streams")
    raw = d.paths.unpack(obs, d.PAIR, requests(seed, rest, length))

    def responses():
        for ids in raw:
            if not all(k in range(len(w.SYMBOLS)) for k in ids):
                raise ValueError("unknown token")
            yield "".join(w.SYMBOLS[k] for k in ids)

    it = responses()
    answers = zip(*[it] * length, strict=True)
    panels = d.e.panel(seed)
    baseline = w.decode(run["observations"][-1], d.b.questions(panels))
    return outcomes(samples(seed, length), answers, baseline)


def describe(source, audit, rests=(0,), length=LENGTH):
    if len(audit["engine"]) != 64:
        raise ValueError("wrong binary")
    groups = {}
    costs = []
    result = {}
    for (run, n), obs in zip(product(source["runs"], rests), audit["runs"], strict=True):
        k = run["arm"]
        scores = recover(run, obs, n, length)
        groups.setdefault((k, n), Counter()).update(scores)
        costs.append(obs["costs"])
        result[run["seed"], k, n] = scores
    print("position", *SAMPLES, "total all OK repeat N lost new changed N lost new")
    for (k, n), c in groups.items():
        print(
            k,
            n,
            *(c["correct", j] for j in SAMPLES),
            sum(c["correct", j] for j in range(1, length + 1)),
            c["complete", length],
            *(c[rel, z] for rel in ("repeat", "changed") for z in ("n", "lost", "new")),
        )
    for (k, n), c in groups.items():
        print("previous", k, n, *(c[l, v] for v in (False, True) for l in ("after", "error")))
    print(
        "seconds CPU KiB",
        sum(a["elapsed_s"] for a in costs),
        sum(a["cpu_s"] for a in costs),
        max(a["peak_rss_kib"] for a in costs),
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    base = r.read(v.source or v.archive.with_name("turns.json.gz"))
    if v.root:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, grouped(base, v.root, v.binary, v.jobs))
    describe(base, r.read(v.archive))
