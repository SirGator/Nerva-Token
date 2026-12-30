"""Learn a second independent comparison without resetting graph state."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_intervening as z

w, r, d, b = z.w, z.r, z.d, z.d.b
SEEDS = (16530, 16531, 16532)
CLOCKS = ((1, 2), (2, 1))
PARAMS = {
    "default": (-4, False, 0),
    "light": (-1, False, 0),
    "slow": (-4, True, 0),
    "feedback": (-4, False, 8),
    "adapt": (-4, True, 8),
    "retain": (-10, False, 0),
}
ARMS = {
    f"{kind}-t{ticks}-n{n}": (kind, ticks, wait, n)
    for kind, (ticks, wait), n in product(PARAMS, CLOCKS, (1, 2))
}


def pair(batch, seed, index):
    # The unmodified order always presents the match before its foil.
    # Split the twelve contrasts across the two positions, then rotate
    # the second pair for half. All four response combinations occur
    # exactly three times, even within an individual optimizer step.
    groups = list(zip(batch[::2], batch[1::2], strict=True))
    if len(groups) != 12 or any(
        (a.answer, u.answer) != ("1.", "2.") or a.prompt[:2] != u.prompt[:2] for a, u in groups
    ):
        raise ValueError("unbalanced training batch")
    label = f"turns/{index}"
    a = w.arrange(groups, seed, label)

    # Avoid duplicating the sample in the next question where feasible.
    def overlap(x, y):
        return x[0].prompt[:2] == y[0].prompt[:2]

    choices = [a[6 + i :] + a[6 : 6 + i] for i in range(6)]
    other = min(choices, key=lambda pairs: sum(map(overlap, a, pairs)))
    blocks = []
    for i, (first, last) in enumerate(zip(a[:6], other, strict=True)):
        for j in (0, 1):
            blocks.append((first[j], last[j ^ int(i >= 3)]))
    return tuple(q for p in w.arrange(blocks, seed, label + "/slots") for q in p)


def batches(seed):
    return [pair(batch, seed, i) for i, batch in enumerate(d.check.v.batches(seed, "near"))]


def settings(seed, spec, *, plastic=False):
    kind, ticks, wait, n = spec
    rec, slow, feedback = PARAMS[kind]
    opts = w.recipe(
        seed, 4, core=32, degree=24, ticks=ticks, gate=(rec, 8, -0.5), plastic=plastic
    ) + [
        "--response-wait",
        str(wait),
    ]
    if slow:
        opts += ["--slow-state", "0.95", "0.05", "-0.75"]
    if feedback:
        opts += ["--input-feedback", str(feedback)]
    if n > 1:
        opts += ["--turns", str(n)]
    return opts


def pairs(seed):
    groups = d.e.panel(seed)["novel"]
    rows = b.questions({"novel": groups})
    primes = []
    for g in groups:
        a = g[0].prompt[:2]
        primes.extend([d.e.example(a, u) for u in (a, a[::-1])])
    return list(product(primes, rows))


def panel(seed):
    return "".join(z.line(a) + z.line(q, 0, "carry") for a, q in pairs(seed))


def probe(run, root, binary):
    seed = run["seed"]
    path = root / run["arm"] / str(seed) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("mismatched model")
    args = run["settings"]
    ticks, wait = int(args[5]), int(args[args.index("--response-wait") + 1])
    clocks = (5 * ticks + wait, 12 * ticks + 2 * wait)

    def pack(stream):
        data = bytearray()
        for i, line in enumerate(stream):
            step, *ids = map(int, line.split())
            if (
                step != clocks[i % 2]
                or len(ids) != 2
                or not all(i in range(len(w.SYMBOLS)) for i in ids)
            ):
                raise ValueError("unexpected answer clock")
            data.extend(d.PAIR.pack(*ids))
        if len(data) != 3456 * 4:
            raise ValueError("incomplete conversations")
        return bytes(data)

    return dict(
        sha256=run["final"],
        **d.paths.replay(
            [binary, "timeline", path, "--response-wait", str(wait)], panel(seed), pack
        ),
    )


def one(root, binary, name, seed, training, spec):
    run = b.run_graph(
        root, binary, name, seed, d.e.panel(seed), training, settings(seed, spec), b.EPOCHS
    )
    run["turns"] = probe(run, root, binary)
    r.write(root / name / str(seed) / "measurements.json.gz", run)
    return run


def train(root, binary, jobs, arms=ARMS, seeds=SEEDS):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        fs = []
        for s in seeds:
            seq = batches(s)
            for k, spec in arms.items():
                fs.append(pool.submit(one, root, binary, k, s, seq, spec))
        return {"version": 1, "engine": w.engines.digest(binary), "runs": [q.result() for q in fs]}


def summarize(sets, baseline, episodes):
    # Recover all 144 comparisons separately for each first question.
    # No filtering of wrong first replies. "both" counts the conjunction.
    answers = {}
    totals = Counter()
    for (a, q), (prior, current) in episodes:
        if prior != baseline[a.prompt]:
            raise ValueError("first answer differs from fresh start")
        y = answers.setdefault(a, {})
        if q.prompt in y:
            raise ValueError("repeated second question")
        y[q.prompt] = current
        totals["responses"] += 1
        totals["second"] += current == q.answer
        totals["both"] += prior == a.answer and current == q.answer
        totals["dots"] += current == ".."
        totals["second-end"] += current.endswith(".")
        totals["after-" + a.answer] += current == q.answer
    if len(answers) != 24 or any(len(y) != 144 for y in answers.values()):
        raise ValueError("missing conversation")
    fresh, stats = d.assess(sets, baseline)
    totals["fresh"] = len(fresh)
    totals["prime"] = sum(baseline[a.prompt] == a.answer for a in answers)
    totals["fresh-paired"] = stats["reversal"]
    always = set()
    for i, (prime, y) in enumerate(answers.items()):
        good, c = d.assess(sets, y)
        always = good if not i else always & good
        totals["second-complete"] += len(good)
        if baseline[prime.prompt] == prime.answer:
            totals["both-complete"] += len(good)
        totals["second-paired"] += c["reversal"]
        totals["second-same"] += c["same"]
        totals["second-first"] += c["first"]
    totals["always-second"] = len(always)
    totals["always"] = len(always & fresh)
    return totals


def score(run):
    s = run["seed"]
    groups = d.e.panel(s)
    baseline = w.decode(run["observations"][-1], b.questions(groups))
    obs = run["turns"]
    if obs["sha256"] != run["final"]:
        raise ValueError("different layout")
    raw = d.paths.unpack(obs, d.PAIR, panel(s))

    def decode(ids):
        if any(i >= len(w.SYMBOLS) for i in ids):
            raise ValueError("invalid answer ID")
        return "".join(w.SYMBOLS[i] for i in ids)

    stream = map(decode, raw)
    return summarize(
        groups["novel"], baseline, zip(pairs(s), zip(stream, stream, strict=True), strict=True)
    )


def verify(data, arms=ARMS, seeds=SEEDS, design=settings, series=batches):
    out = {}
    train = {}
    for (s, k), run in zip(product(seeds, arms), data["runs"], strict=True):
        if s not in train:
            train[s] = series(s)
        opts = design(s, arms[k])
        checks = b.check_run(data, run, k, s, train[s], opts, b.EPOCHS, d.e.panel(s))
        totals = score(run)
        if checks[-1]["novel"]["complete"] != totals["fresh"]:
            raise ValueError("different novel names")
        totals["known"] = checks[-1]["train"]["complete"]
        out[s, k] = totals
    return out


KEYS = [
    "known",
    "fresh",
    "prime",
    "second-same",
    "second-paired",
    "second",
    "second-complete",
    "both",
    "both-complete",
    "always-second",
    "always",
    "dots",
]


def describe(data, arms=ARMS, seeds=SEEDS, **options):
    rows = verify(data, arms, seeds, **options)
    print("arm", *KEYS)
    for k in arms:
        totals = Counter()
        for s in seeds:
            totals.update(rows[s, k])
        print(k, *(totals[i] for i in KEYS))
    w.costs(data["runs"])
    costs = [v["turns"]["costs"] for v in data["runs"]]
    print("turns cpu,KiB", sum(v["cpu_s"] for v in costs), max(v["peak_rss_kib"] for v in costs))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(r.read(v.archive))
