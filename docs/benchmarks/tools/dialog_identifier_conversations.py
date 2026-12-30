"""Repeat ordinary German requests without resetting neurons or fast traces."""

import argparse
from collections import Counter
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import dialog_identifier_endings as p

r = p.r
SEED = 16464
COUNTS = (1, 4, 2, 8)
LENGTH = 8
FINGERPRINT = "0ce38df2df4bb7b9e1ef3d140944d3707531340d4557f3940bd62d3a511f3d84"


def recipe(count):
    if count not in COUNTS:
        raise ValueError("unscheduled number of training turns")
    return p.recipe(SEED) + (["--turns", count] if count > 1 else [])


def cases():
    views = p.probes()
    items = p.base.prompts() + views[:512] + views[1536:2048]
    if len({q.key for q in items}) != 3072 or p.p.fingerprint(items) != FINGERPRINT:
        raise ValueError("changed request suite")
    return items


def columns(items):
    # Independent permutations with no repeated request within a row.
    # A shuffle followed by rotations would give a fixed successor.
    if len(items) != 3072:
        raise ValueError("missing requests")
    occupied = [set() for _ in items]
    for j in range(LENGTH):
        ids = sorted(range(len(items)), key=lambda i: p.p.sha(f"program-stream/{j}/{i}"))
        for i, k in enumerate(ids):
            if k in occupied[i]:
                choice = next(
                    l for l, x in enumerate(ids) if x not in occupied[i] and k not in occupied[l]
                )
                ids[i], ids[choice] = ids[choice], ids[i]
        for i, k in enumerate(ids):
            if k in occupied[i]:
                raise ValueError("duplicate within conversation")
            occupied[i].add(k)
        yield [items[i] for i in ids]


def requests(items):
    return list(chain.from_iterable(zip(*columns(items), strict=True)))


def capture(path, binary, count):
    args = SimpleNamespace(
        arm="mix", seed=SEED, ticks=2, response_wait=0, device=0, binary=binary, plain=False
    )
    obs = p.capture(args, path)
    args.label = f"dialogue-eight-{count}"
    obs["trained_turns"] = count
    obs["stream"] = p.base.engines.direct(args, requests(cases()), turns=LENGTH)
    return obs


def fit(root, binary, count, design=recipe):
    p.prepare(root, binary, "mix")
    path = p.base.jobs.train(root, design(count), binary=binary, device=0, checkpoint_every=9)
    return capture(path, binary, count)


def reference(obs):
    a = obs["endings"]["trajectory"][-1]["records"]
    rows = obs["records"] + a[:512] + a[1536:2048]
    return {q.key: y for q, y in zip(cases(), rows, strict=True)}


def category(case):
    return case.key.split("-", 1)[0] if case.group == "letters" else case.group


def measure(old, items, answers):
    totals = Counter()
    before = {q.key: p.p.grade(q, old[q.key])["correct"] for q in items}
    hits = Counter()
    for i, (q, y) in enumerate(zip(requests(items), answers, strict=True)):
        j = i % LENGTH + 1
        if j == 1:
            if old[q.key] != y:
                raise ValueError("first request differs from isolated request")
            clean = True
        if len(y["ids"]) != y["tokens"] or y["prompt_tokens"] != old[q.key]["prompt_tokens"]:
            raise ValueError("output length or request tokenization changed")
        g = p.p.grade(q, y)
        clean = clean and bool(g["correct"])
        hits[q.key] += g["correct"]
        for key in ("correct", "parsed", "op", "name", "number", "length", "invalid", "exact"):
            totals[j, key] += g[key]
        totals[j, "complete"] += clean
        totals[j, "lost"] += before[q.key] and not g["correct"]
        totals[j, "new"] += not before[q.key] and g["correct"]
        totals[j, "unchanged"] += y["ids"] == old[q.key]["ids"] and y["stop"] == old[q.key]["stop"]
        totals[j, category(q)] += g["correct"]
    for q in items:
        successes = hits[q.key]
        totals["positions", successes] += 1
        if successes == LENGTH:
            totals["retained", category(q)] += 1
    totals["retained"] = totals["positions", LENGTH]
    return totals


def verify(obs, design=recipe):
    b = obs["endings"]
    if (b["arm"], b["seed"], b["ticks"], b["wait"], b["metadata"]["device"]) != (
        "mix",
        SEED,
        2,
        0,
        0,
    ):
        raise ValueError("unexpected training conditions")
    p.verify(obs, settings=design(obs["trained_turns"]))
    stream = obs["stream"]
    if (
        any(obs[k] != stream[k] for k in ("engine_sha256", "sha256", "bytes"))
        or stream["options"] != ["--device", "0", "batch", "--carry"]
        or stream["turns"] != LENGTH
        or min(stream[k] for k in ("peak_rss_kib", "elapsed_s", "cpu_s")) <= 0
    ):
        raise ValueError("wrong checkpoint or evaluation command")
    return measure(reference(obs), cases(), stream["records"])


def describe(obs, design=recipe):
    c = verify(obs, design)
    b = obs["endings"]
    n = obs["trained_turns"]
    m, last = b["metadata"], b["curve"][-1]
    print(
        "training",
        n,
        *(last[k] for k in ("update", "transitions", "targets", "train_nll", "neurons", "edges")),
        *(m[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib", "sampled_peak_mib")),
    )
    fields = [
        "correct",
        "complete",
        "name",
        "op",
        "number",
        "parsed",
        "exact",
        "length",
        "invalid",
        "unchanged",
        "lost",
        "new",
    ]
    categories = sorted(set(map(category, cases())))
    print("position", *fields, *categories)
    for j in range(1, LENGTH + 1):
        print(j, *(c[j, f] for f in fields + categories))
    print("summary", n, c[1, "correct"], c[LENGTH, "correct"], c["retained"], c[LENGTH, "complete"])
    print("solved-position-count", n, *(c["positions", j] for j in range(LENGTH + 1)))
    print("retained-by-category", n, *(c["retained", k] for k in categories))
    tests = [obs, obs["stream"], *b["trajectory"]]
    print(
        "tests",
        sum(y["elapsed_s"] for y in tests),
        sum(y["cpu_s"] for y in tests),
        max(y["peak_rss_kib"] for y in tests),
    )
    return c


def compare(rows):
    if (
        len(rows) != len(COUNTS)
        or len({o["engine_sha256"] for o in rows}) != 1
        or {o["trained_turns"] for o in rows} != set(COUNTS)
    ):
        raise ValueError("unmatched engine or training conditions")
    scores = {o["trained_turns"]: describe(o) for o in rows}
    initial, follow = (scores[4][j, "correct"] - scores[1][j, "correct"] for j in (1, LENGTH))
    print("primary", initial, follow, initial >= -154 and follow >= 308)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, nargs="+")
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--count", type=int, choices=COUNTS)
    a = cli.parse_args()
    if a.train:
        if len(a.archive) != 1 or not a.binary or a.count is None or a.archive[0].exists():
            cli.error("specify one new archive, --binary, --count and a new --train directory")
        r.write(a.archive[0], fit(a.train, a.binary, a.count))
    if len(a.archive) == 1:
        describe(r.read(a.archive[0]))
    else:
        compare([r.read(t) for t in a.archive])
