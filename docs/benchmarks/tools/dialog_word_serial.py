"""Can a single network spell new triples from matched first and second order evidence?"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_steps as w

SEEDS = range(17035, 17041)
ARMS = ("short", "mixed", "triple")
EPOCHS = 4
ALPHABET = "ABCDEF"
UPDATES = 1500


class Spell(w.Case):
    @property
    def limit(self):
        # The decoder is never told the length of the requested answer.
        return 5


def orders(letters):
    return [Spell(s + "?", s + ".") for s in map("".join, permutations(letters))]


def partition(letters):
    """Two complementary 2-(6,3,2) designs, with all six orders per block."""
    if len(letters) != 6 or set(letters) != set(ALPHABET):
        raise ValueError("use each of the six ports exactly once")
    train = set()
    for i in range(5):
        a, b1 = letters[i], letters[(i + 1) % 5]
        for c in (letters[5], letters[(i + 3) % 5]):
            train.add(frozenset((a, b1, c)))
    return [
        [orders(t) for t in combinations(ALPHABET, 3) if (frozenset(t) in train) == known]
        for known in (True, False)
    ]


def panel(seed):
    train, novel = partition(w.arrange(ALPHABET, seed, "triple/ports"))
    singles = [orders(a) for a in ALPHABET]
    pairs = [orders(t) for t in combinations(ALPHABET, 2)]
    repeated = []
    for a in ALPHABET:
        for c in ALPHABET:
            if a != c:
                names = (a + a + c, a + c + a, c + a + a)
                repeated.extend([[Spell(s + "?", s + ".")] for s in names])
    return {
        "train": singles + pairs + train,
        "novel": novel,
        "repeat": repeated,
        "same": [[Spell(a * 3 + "?", a * 3 + ".")] for a in ALPHABET],
        "longer": [orders(t) for t in combinations(ALPHABET, 4)],
    }


def batches(seed, arm, groups):
    source = groups["train"]
    if arm == "triple":
        return b.batches_for(source[21:], seed, "triples", UPDATES)
    if arm not in ARMS:
        raise ValueError("unknown exercise plan")
    first = b.batches_for(source[:6], seed, "single", 150)
    pairs = b.batches_for(source[6:21], seed, "pairs", 450)
    triples = b.batches_for(source[21:], seed, "triples", 900)
    return schedule(seed, arm, first, pairs, triples)


def schedule(seed, arm, first, pairs, triples):
    if (len(first), len(pairs), len(triples)) != (150, 450, 900) or arm not in ("short", "mixed"):
        raise ValueError("wrong number of updates per length or unknown order")
    steps = first[:75] + pairs[:300]
    for i in range(3):
        part = (
            first[75 + i * 25 : 100 + i * 25]
            + pairs[300 + i * 50 : 350 + i * 50]
            + triples[300 * i : 300 * (i + 1)]
        )
        steps.extend(w.arrange(part, seed, f"blend/{i}"))
    return steps if arm == "short" else w.arrange(steps, seed, "shuffle")


def settings(seed):
    return w.recipe(seed, EPOCHS, core=24, degree=20, ticks=2)


def one(root, binary, arm, seed):
    groups = panel(seed)
    return b.run_graph(
        root, binary, arm, seed, groups, batches(seed, arm, groups), settings(seed), EPOCHS
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        tasks = [pool.submit(one, root, binary, a, s) for s, a in product(SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [t.result() for t in tasks],
        }


def score(groups, outputs):
    counts = Counter()
    for block in groups:
        hits = 0
        for q in block:
            y = outputs[q.prompt]
            if len(y) != q.limit:
                raise ValueError("incomplete generation")
            word = q.answer[:-1]
            body, marker, _ = y.partition(".")
            exact = bool(marker) and body == word
            hits += exact
            counts.update(
                n=1,
                exact=exact,
                spelled=y.startswith(word),
                items=bool(marker) and sorted(body) == sorted(word),
                ended=bool(marker) and len(body) == len(word),
            )
            for i, c in enumerate(word):
                counts["position", i] += i < len(body) and body[i] == c
            if len(word) == 3 and len(body) >= 2 and body[1] != word[1]:
                counts["second_from_last"] += y[1] == word[2]
                counts["second_from_first"] += y[1] == word[0]
                counts["second_only"] += y[0] == word[0] and y[2:4] == q.answer[2:]
        counts.update(groups=1, complete=hits == len(block))
    return counts


def verify(data):
    if data["version"] != 1:
        raise ValueError("unknown format")
    summary = {a: [] for a in ARMS}
    for (s, a), run in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        g = panel(s)
        b.check_run(data, run, a, s, batches(s, a, g), settings(s), EPOCHS, g)
        parts = dict(
            single=g["train"][:6],
            pair=g["train"][6:21],
            triple=g["train"][21:],
            **{k: v for k, v in g.items() if k != "train"},
        )
        stages = []
        for obs in run["observations"]:
            out = w.decode(obs, b.questions(g))
            stages.append({k: score(v, out) for k, v in parts.items()})
        summary[a].append(stages)
    return summary


def describe(data):
    print(
        "plan epoch single pair train novel blocks positions123 items ended spelled repeat same longer | blocks per seed"
    )
    results = verify(data)
    scores = {}
    for a, runs in results.items():
        for i in range(EPOCHS):
            agg = {k: b.aggregate(runs, k, i) for k in runs[0][i]}
            v = agg["novel"]
            print(
                a,
                i + 1,
                *(agg[k]["exact"] for k in ("single", "pair", "triple", "novel")),
                v["complete"],
                *(v["position", p] for p in range(3)),
                *(v[k] for k in ("items", "ended", "spelled")),
                *(agg[k]["exact"] for k in ("repeat", "same", "longer")),
                "|",
                *(stages[i]["novel"]["complete"] for stages in runs),
            )
        final = b.aggregate(runs, "novel")
        print(
            "novel middle first/last and isolated",
            *(final[k] for k in ("second_from_first", "second_from_last", "second_only")),
        )
        print("exact by seed", *(stages[-1]["novel"]["exact"] for stages in runs))
        scores[a] = [stages[-1]["novel"]["complete"] for stages in runs]
        reliable = sum(n >= 7 for n in scores[a])
        known = b.aggregate(runs, "triple")["exact"]
        print(
            "candidate",
            a,
            sum(scores[a]),
            reliable,
            known,
            sum(scores[a]) >= 42 and reliable >= 4 and known >= 342,
        )
    deltas = [u - v for u, v in zip(scores["short"], scores["mixed"], strict=True)]
    wins = sum(d > 0 for d in deltas)
    print("order", deltas, sum(deltas), wins, sum(deltas) >= 6 and wins >= 4)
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
    describe(r.read(args.archive))
