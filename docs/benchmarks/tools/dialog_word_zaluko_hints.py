"""Give one relevant or irrelevant definition before requiring two bindings."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import chain, permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_steps as w
import dialog_word_zaluko as z

ARMS = {
    "single": "SSSS",
    "staged": "SSDD",
    "last": "DSSD",
    "repeat": "SDSD",
    "shuffle": "SSDD",
    "paired": "SSDD",
    "double": "DDDD",
}


def hint(a, name, animal):
    return w.Case(
        z.introduce(a, animal) + z.ask("value", name),
        z.CATEGORY[animal] if a == name else z.UNKNOWN,
    )


def singles(seed):
    # Under every cause (Wolf or Rabe), change only the queried name.
    # Two matched and one missing query per triple keep the three labels equiprobable.
    return [
        [hint(left, q, animal) for animal in z.CATEGORY for left, q in ((a, a), (c, c), (a, c))]
        for a, c in permutations(z.names(seed, z.TRAIN), 2)
    ]


def training(seed, arm):
    steps = []
    s = d = 0
    for kind in ARMS[arm]:
        if kind == "S":
            steps.append(b.batches_for(singles(seed), seed, f"one-definition/{s}", z.STEPS))
            s += 1
        else:
            steps.append(z.stage(seed, "D", d * 4))
            d += 1
    seq = list(chain.from_iterable(steps))
    if arm == "shuffle":
        return w.arrange(seq, seed, "one-definition/mix")
    if arm == "paired":
        seq = []
        for i, j in ((0, 2), (1, 3)):
            for left, right in zip(steps[i], steps[j], strict=True):
                for start in (0, 12):
                    seq.append(left[start : start + 12] + right[start : start + 12])
    return seq


def panel(seed):
    names = z.names(seed, z.NEW)
    groups = z.panel(seed)
    take = {k: groups[k] for k in ("value", "single", "bare", "category")}
    take["absent-single"] = [[hint(a, c, i) for i in z.CATEGORY] for a, c in permutations(names, 2)]
    # Two groups of orthographic controls with familiar names, not held-out targets.
    seen = z.names(seed, z.TRAIN)
    take["train"] = [
        [hint(a, c, i) for i in z.CATEGORY]
        for j, a in enumerate(seen)
        for c in (a, seen[(j + 1) % 24], seen[(j + 6) % 24])
    ]
    return take


def one(root, binary, arm, seed):
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        panel(seed),
        training(seed, arm),
        z.settings(seed, "value"),
        z.EPOCHS,
        z.ALPHABET,
    )


def train(root, binary, jobs, arms=None, seeds=None):
    root.mkdir()
    arms = tuple(arms or ARMS)
    seeds = tuple(seeds or z.SEEDS[:1])
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(seeds, arms)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "arms": arms,
            "seeds": seeds,
            "runs": [f.result() for f in futures],
        }


def selectivity(groups, y):
    # For each definition, keep the state fixed and vary the name at query.
    # This is an offline evaluation. The model never sees an answer table.
    names = tuple(g[0].prompt.split(" ")[1] for g in groups["single"])
    if len(set(names)) != len(names):
        raise ValueError("duplicate single-definition name")
    profiles = set()
    score = Fraction()
    specific = 0
    for i, a in enumerate(names):
        for animal, answer in z.CATEGORY.items():
            row = tuple(y[hint(a, c, animal).prompt] for c in names)
            if row[i] == answer:
                n = sum(value != z.UNKNOWN for value in row)
                score += Fraction(1, n)
                specific += n == 1
                profiles.add(row)
    if not specific <= score <= len(profiles):
        raise ValueError("selective credit inconsistent with observed profiles")
    return Counter(credit=score, specific=specific, profiles=len(profiles))


def evaluate(groups, y):
    result = {k: w.score(v, y) for k, v in groups.items() if k != "value"}
    result["value"] = z.evidence(groups["value"], y)
    match = groups["single"]
    other = groups["absent-single"]
    # Fix the definition and vary the name at the end of the question.
    n = len(match)
    assert len(other) == n * (n - 1)
    contrasts = []
    for j, g in enumerate(match):
        wrong = other[j * (n - 1) : (j + 1) * (n - 1)]
        contrasts.append(g + list(chain.from_iterable(wrong)))
        for h in wrong:
            for a, c in zip(g, h, strict=True):
                assert a.prompt.split("Wie")[0] == c.prompt.split("Wie")[0]
                result["absent-single"]["copied"] += y[c.prompt] == a.answer
                result["absent-single"]["unchanged"] += y[c.prompt] == y[a.prompt]
                result["absent-single"]["paired"] += (
                    y[c.prompt] == z.UNKNOWN and y[a.prompt] == a.answer
                )
    result["consistent"] = w.score(contrasts, y)
    result["consistent"].update(selectivity(groups, y))
    assert result["absent-single"]["copied"] + result["absent-single"]["exact"] <= len(other) * 2
    return result


def verify(data):
    arms, seeds = data["arms"], data["seeds"]
    assert arms and seeds and len(set(arms)) == len(arms) and len(set(seeds)) == len(seeds)
    take = {}
    assert data["version"] == 1
    for (seed, arm), run in zip(product(seeds, arms), data["runs"], strict=True):
        groups = panel(seed)
        seq = training(seed, arm)
        if arm == "double":
            assert seq == z.training(seed, "value")
        if arm not in ("single", "double"):
            ref = training(seed, "staged")
            assert Counter(chain.from_iterable(seq)) == Counter(chain.from_iterable(ref))
            if arm != "paired":
                assert Counter(seq) == Counter(ref)
        b.check_run(
            data, run, arm, seed, seq, z.settings(seed, "value"), z.EPOCHS, groups, z.ALPHABET
        )
        assert Counter(q.answer for q in chain.from_iterable(seq)) == dict.fromkeys(
            ("2.", "4.", "?."), len(seq) * 8
        )
        take.setdefault(arm, []).append(
            [
                evaluate(groups, w.decode(o, b.questions(groups), z.ALPHABET))
                for o in run["observations"]
            ]
        )
    return take


def describe(data):
    print(
        "arm epoch one matching absent copied unchanged paired consistent specific credit profiles familiar bare class two referred complete missing full"
    )
    for arm, runs in verify(data).items():
        for j in range(z.EPOCHS):
            missing = b.aggregate(runs, "absent-single", j)
            double = b.aggregate(runs, "value", j)
            print(
                arm,
                j + 1,
                b.aggregate(runs, "single", j)["exact"],
                *(missing[k] for k in ("exact", "copied", "unchanged", "paired")),
                *(
                    b.aggregate(runs, "consistent", j)[k]
                    for k in ("complete", "specific", "credit", "profiles")
                ),
                *(b.aggregate(runs, k, j)["exact"] for k in ("train", "bare", "category")),
                *(double[k] for k in ("exact", "complete", "missing", "full")),
            )
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--arms", nargs="+", choices=ARMS)
    cli.add_argument("--seeds", nargs="+", type=int)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs, args.arms, args.seeds)
        r.write(args.archive, d)
    describe(r.read(args.archive))
