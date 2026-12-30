"""Choose one of two entirely new words with an early or late single-neuron cue."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, combinations, product
from pathlib import Path

import dialog_word_serial as s

b, w, r = s.b, s.w, s.r
SEEDS = range(17035, 17039)
SCHEDULES = ("stages", "mixed", "direct")
CUES = ("late", "early")
ARMS = tuple(f"{cue}-{plan}" for cue, plan in product(CUES, SCHEDULES))
EPOCHS = 4
UPDATES = 1180


def block(u, v, cue):
    if cue not in CUES or u == v or len(u) != len(v):
        raise ValueError("two different equal-length words and a fixed cue position required")
    rows = []
    for a, z in ((u, v), (v, u)):
        words = a + "|" + z
        for word, key in zip((a, z), "12", strict=True):
            rows.append(s.Spell(words + key if cue == "late" else key + words, word + "."))
    return tuple(rows)


def parts(seed, cue):
    x = s.panel(seed)
    singles, pairs, triples, novel = x["train"][:6], x["train"][6:21], x["train"][21:], x["novel"]

    def choose(groups):
        words = [q.answer[:-1] for q in chain.from_iterable(groups)]
        return [block(a, z, cue) for a, z in combinations(words, 2)]

    return {
        "single": singles,
        "pair": pairs,
        "triple": triples,
        "one": choose(singles),
        "two": choose(pairs),
        "known": choose(triples),
        "copy": novel,
        "novel": choose(novel),
    }


def pool(p):
    return {
        "train": list(
            chain.from_iterable(p[k] for k in ("single", "pair", "triple", "one", "two", "known"))
        ),
        "copy": p["copy"],
        "novel": p["novel"],
    }


def batches(p, seed, plan):
    if plan == "direct":
        return b.batches_for(p["known"], seed, "direct", UPDATES * EPOCHS)
    if plan not in SCHEDULES:
        raise ValueError("unexpected selection schedule")
    first = []
    for key, n in (
        ("single", 25),
        ("pair", 75),
        ("triple", 175),
        ("one", 25),
        ("two", 290),
        ("known", 590),
    ):
        first.extend(b.batches_for(p[key], seed, key, n))
    if len(first) != UPDATES:
        raise ValueError("uneven development")
    turns = first.copy() if plan == "stages" else w.arrange(first, seed, "mix/0")
    for ep in range(1, EPOCHS):
        turns.extend(w.arrange(first, seed, f"mix/{ep}"))
    return turns


def settings(seed):
    return w.recipe(seed, EPOCHS, core=32, degree=24, ticks=1) + [
        "--input-pauses",
        "even",
        "7",
        "1",
        "--response-wait",
        "1",
    ]


def one(root, binary, arm, seed):
    cue, plan = arm.split("-")
    p = parts(seed, cue)
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        pool(p),
        batches(p, seed, plan),
        settings(seed),
        EPOCHS,
        input_wait=1,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as worker:
        tasks = [worker.submit(one, root, binary, arm, seed) for seed, arm in product(SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in tasks],
        }


def score(groups, y):
    # The first full stop ends the word. Later neural activity is ignored.
    counts = Counter()
    observed = set()
    for block in groups:
        if (
            len(block) != 4
            or block[0].answer != block[3].answer
            or block[1].answer != block[2].answer
        ):
            raise ValueError("expected both orders and both choices")
        u, z = block[0].answer[:-1], block[1].answer[:-1]
        reorder = sorted(u) == sorted(z)
        same = sum(a == b for a, b in zip(u, z, strict=True))
        hits = 0
        choices = []
        for i, q in enumerate(block):
            raw = y[q.prompt]
            if len(raw) != q.limit:
                raise ValueError("incomplete prediction")
            body, stop, _ = raw.partition(".")
            choices.append(body if stop else None)
            exact = (body + stop) == q.answer
            hits += exact
            counts["n"] += 1
            counts["exact"] += exact
            counts["first" if i % 2 == 0 else "second"] += exact
            counts["other"] += (body + stop) == block[i ^ 1].answer
            counts["ended"] += bool(stop) and len(body) == len(u)
            for k, ch in enumerate(q.answer[:-1]):
                counts["position", k] += body[k : k + 1] == ch
        for i in (0, 2):
            a, c = choices[i : i + 2]
            observed.add((a, c))
            counts["different_start"] += u[0] != z[0]
            counts["changed_start"] += y[block[i].prompt][0] != y[block[i + 1].prompt][0]
            counts["selected_start"] += (
                u[0] != z[0]
                and y[block[i].prompt][0] == block[i].answer[0]
                and y[block[i + 1].prompt][0] == block[i + 1].answer[0]
            )
            if len(u) == 3:
                counts["first_triple"] += a is not None and len(a) == 3
                if a is not None and len(a) == 3:
                    counts["first_unique", len(set(a))] += 1
                for k, ch in enumerate(block[i].answer[:-1]):
                    counts["first_position", k] += a is not None and a[k : k + 1] == ch
            counts["both"] += a == block[i].answer[:-1] and c == block[i + 1].answer[:-1]
            counts["unchanged"] += a == c
        counts["groups"] += 1
        counts["complete"] += hits == 4
        counts["reorder"] += reorder
        counts["order_complete"] += reorder and hits == 4
        counts["same", same] += 1
        counts["complete", same] += hits == 4
    # For the late cue D lower-bounds state diversity before the final
    # digit. For early trials these are two different histories.
    counts["diversity"] = len(observed)
    if counts["both"] > len(observed) or counts["exact"] > 2 * counts["groups"] + len(observed):
        raise ValueError("duplicate or misaligned selection probes")
    return counts


def matched(groups, y):
    """Change one input letter and compare the entire free response under either cue."""
    trials = {}
    words = set()
    for group in groups:
        for i in (0, 2):
            pair = tuple(q.answer[:-1] for q in group[i : i + 2])
            if pair in trials or len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError("one observation required for each distinct ordered pair")
            words.update(pair)
            trials[pair] = tuple(y[q.prompt].partition(".")[0] for q in group[i : i + 2])
    if len(words) != 60 or len(trials) != len(words) * (len(words) - 1):
        raise ValueError("incomplete set of ordered pairs")
    counts = Counter()
    for k in range(3):
        options = {}
        for word in sorted(words):
            if len(word) != 3:
                raise ValueError("expected three-letter words")
            options.setdefault(word[:k] + word[k + 1 :], []).append(word)
        if len(options) != 30 or any(len(v) != 2 for v in options.values()):
            raise ValueError("two possible letters required at each location")
        for a, b in options.values():
            for z in words - {a, b}:
                for slot in (0, 1):
                    left, right = ((a, z), (b, z)) if slot == 0 else ((z, a), (z, b))
                    for cue in (0, 1):
                        u, v = trials[left][cue], trials[right][cue]
                        key = (slot, cue, k)
                        x, t = u[k : k + 1], v[k : k + 1]
                        counts[key, "trials"] += 1
                        counts[key, "changed"] += u != v
                        counts[key, "position"] += x != t
                        counts[key, "aligned"] += x == a[k] and t == b[k]
                        counts[key, "reversed"] += x == b[k] and t == a[k]
                        counts[key, "correct"] += u == left[cue] and v == right[cue]
    return counts


def report_matched(arm, counts):
    for slot, cue in product((0, 1), repeat=2):
        print(
            arm,
            "change",
            slot + 1,
            "cue",
            cue + 1,
            *[
                tuple(
                    counts[(slot, cue, k), m]
                    for m in ("trials", "changed", "position", "aligned", "reversed", "correct")
                )
                for k in range(3)
            ],
        )


def verify(data):
    if data["version"] != 1:
        raise ValueError("unknown choice archive")
    results = {a: [] for a in ARMS}
    for (seed, arm), run in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        cue, plan = arm.split("-")
        p = parts(seed, cue)
        g = pool(p)
        schedule = batches(p, seed, plan)
        b.check_run(data, run, arm, seed, schedule, settings(seed), EPOCHS, g, input_wait=1)
        if [int(v["update"]) for v in run["curve"] if int(v["update"]) % UPDATES == 0] != [
            i * UPDATES for i in range(1, EPOCHS + 1)
        ]:
            raise ValueError("incorrect observations")
        rows = []
        for obs in run["observations"]:
            y = w.decode(obs, b.questions(g))
            rows.append(
                {
                    k: (score if k in ("one", "two", "known", "novel") else s.score)(groups, y)
                    for k, groups in p.items()
                }
            )
        rows[-1]["matched"] = matched(p["novel"], y)
        results[arm].append(rows)
    return results


def assess(novel, known):
    return sum(novel) >= 3540 and known >= 5664 and sum(n >= 708 for n in novel) >= 3


def effect(stages, mixed):
    change = [x - y for x, y in zip(stages, mixed, strict=True)]
    return change, sum(change) >= 708 and sum(x > 0 for x in change) >= 3


def report(data):
    result = verify(data)
    scores = {}
    for arm, runs in result.items():
        stats = {k: sum((x[-1][k] for x in runs), Counter()) for k in runs[0][-1]}
        n = stats["novel"]
        scores[arm] = [x[-1]["novel"]["complete"] for x in runs]
        print(
            arm,
            "by seed",
            scores[arm],
            "by epoch",
            *[sum(x["novel"]["complete"] for x in v) for v in zip(*runs, strict=True)],
        )
        print(
            arm,
            "words",
            *[stats[k]["exact"] for k in ("single", "pair", "triple", "copy")],
            "choice",
            *[stats[k]["complete"] for k in ("one", "two", "known", "novel")],
            assess(scores[arm], stats["known"]["complete"]),
        )
        print(arm, "novel", dict(n))
        print(arm, "known", stats["known"]["first"], stats["known"]["second"])
        report_matched(arm, stats["matched"])
        print(arm, "observed pairs by seed", *[row[-1]["novel"]["diversity"] for row in runs])
    for cue in CUES:
        print(cue, "stages - mixed", *effect(scores[cue + "-stages"], scores[cue + "-mixed"]))
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs))
    report(r.read(args.archive))
