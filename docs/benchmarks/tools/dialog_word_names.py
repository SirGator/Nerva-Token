"""Ask about new spellings. Both names in a novel assignment are withheld."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_steps as w

# Presence of the two literal delimiters, earlier practice and evaluation target.
ARMS = {
    "normal": ("|", "?", "uniform", "bind"),
    "contrast": ("|", "?", "contrast", "bind"),
    "shuffled": ("|", "?", "shuffle", "bind"),
    "without-bar": ("", "?", "contrast", "bind"),
    "without-mark": ("|", "", "contrast", "bind"),
    "short": ("", "", "contrast", "bind"),
    "short-uniform": ("", "", "uniform", "bind"),
    "locate": ("|", "?", "uniform", "locate"),
    "locate-short": ("", "", "uniform", "locate"),
    "ordinal": ("|", "?", "uniform", "ordinal"),
    "first-position": ("|", "?", "locate", "bind"),
    "first-ordinal": ("|", "?", "ordinal", "bind"),
}
HALF = 1224


def make_group(a, b_name, bar, mark, mode):
    result = []
    for i, j in product("12", repeat=2):
        history = a + i + bar + b_name + j + mark
        for t, (name, value) in enumerate(((a, i), (b_name, j)), 1):
            cue = str(t) if mode == "ordinal" else name
            target = str(t) if mode == "locate" else value
            result.append(w.Case(history + cue, target + "."))
    return result


def names(seed, pairs):
    return r.orientations(w.check.rename(pairs, seed))


def groups(seed, pairs, bar, mark, mode):
    return [make_group(a, z, bar, mark, mode) for a, z in permutations(names(seed, pairs), 2)]


def panels(seed, arm):
    bar, mark, _, mode = ARMS[arm]
    return {
        k: groups(seed, pairs, bar, mark, mode)
        for k, pairs in (("train", r.BALANCED), ("novel", r.HELD))
    }


def batches(seed, arm):
    bar, mark, schedule, mode = ARMS[arm]
    study = groups(seed, r.BALANCED, bar, mark, mode)
    if schedule == "uniform":
        return b.batches_for(study, seed, "both", 2 * HALF)
    if schedule in ("contrast", "shuffle"):
        pre = [g[2:6] for g in study]
    else:
        pre = groups(seed, r.BALANCED, bar, mark, schedule)
    result = b.batches_for(pre, seed, "both", HALF) + b.batches_for(study, seed, "both", HALF)
    return w.arrange(result, seed, "names-mix") if schedule == "shuffle" else result


def one(root, binary, arm, seed):
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        panels(seed, arm),
        batches(seed, arm),
        b.recipe(seed, "pause"),
        b.EPOCHS,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for a, s in product(ARMS, b.SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def relation(a, z):
    if a == z:
        raise ValueError("the two names must differ")
    if a == z[::-1]:
        return "reverse"
    if a[0] == z[0]:
        return "same-first"
    if a[1] == z[1]:
        return "same-last"
    return "different"


def verify(data):
    take = {}
    for (arm, seed), run in zip(product(ARMS, b.SEEDS), data["runs"], strict=True):
        training = batches(seed, arm)
        groups = panels(seed, arm)
        stats = b.check_run(
            data, run, arm, seed, training, b.recipe(seed, "pause"), b.EPOCHS, groups
        )
        strata = {}
        for g, (a, z) in zip(groups["novel"], permutations(names(seed, r.HELD), 2), strict=True):
            strata.setdefault(relation(a, z), []).append(g)
        for row, d in zip(stats, run["observations"], strict=True):
            y = w.decode(d, b.questions(groups))
            for k, sub in strata.items():
                row[k] = b.diagnostics(sub, y)
        take.setdefault(arm, []).append(stats)
    return take


def describe(data):
    print(
        "arm epoch train exact+groups, new exact+groups, conflicts, complete same-first/last/reverse/different"
    )
    for mode, runs in verify(data).items():
        for i in [1, 3]:
            a, x = (b.aggregate(runs, part, i) for part in ("train", "novel"))
            print(
                mode,
                i + 1,
                a["exact"],
                a["complete"],
                x["exact"],
                x["complete"],
                x["first_conflict"],
                x["second_conflict"],
                *(
                    b.aggregate(runs, k, i)["complete"]
                    for k in ("same-first", "same-last", "reverse", "different")
                ),
            )
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive))
