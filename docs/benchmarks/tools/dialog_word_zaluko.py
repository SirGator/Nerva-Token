"""Developmental probe for an unseen word, relevant definitions and missing context."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_steps as w

SYLLABLES = ("za", "lu", "ko", "fe", "mi", "ra")
TRAIN = ((1, 4), (5, 2), (2, 3), (4, 3))
NEW = ((1, 2), (5, 4))
CATEGORY = {"Wolf": "4.", "Rabe": "2."}
QUERY = {"value": "Wie viele Beine hat ein ", "position": "An welcher Stelle steht "}
UNKNOWN = "?."
SEEDS = (16530, 16531, 16532)
ALPHABET = "".join(
    sorted(
        set(
            "Ein ist ein .WolfRabe?124"
            + "".join(QUERY.values())
            + "".join(x + x.capitalize() for x in SYLLABLES)
        )
    )
)
STEPS = 1104
EPOCHS = 4
PLANS = {
    "known": "KKVV",  # first two names, initially different classes, unknown never a target
    "value": "DDDD",
    "position": "PPPP",
    "staged": "PPDD",
    "mixed": "PPDD",
    "contrast": "XXDD",
    "repeat": "PDPD",
    "combined": "PPDD",
}
# Independent experimental factors can be selected before training.
ARMS = {name: (name, 1) for name in PLANS} | {
    name + "-2": (name, 2)
    for name in ("known", "value", "position", "mixed", "contrast", "combined")
}


def names(seed, offsets):
    # The first three syllables always allow the user's probe "Zaluko".
    letters = SYLLABLES[:3] + tuple(w.arrange(SYLLABLES[3:], seed, "zaluko/syllables"))
    return [
        "".join(letters[j % 6] for j in (i, i + a, i + z)).capitalize()
        for a, z in offsets
        for i in range(6)
    ]


def ask(task, name):
    return QUERY[task] + name + "?"


def introduce(name, animal):
    return f"Ein {name} ist ein {animal}. "


def group(a, z, other, task):
    if len({a, z, other}) != 3:
        raise ValueError("the two defined names and the absent name must differ")
    return [
        w.Case(introduce(a, i) + introduce(z, j) + ask(task, q), answer)
        for i, j in product(CATEGORY, repeat=2)
        for q, answer in (
            (a, CATEGORY[i] if task == "value" else "1."),
            (z, CATEGORY[j] if task == "value" else "2."),
            (other, UNKNOWN),
        )
    ]


def triples(words, cycle=0):
    # Every name has the same frequency in each role, including absent.
    # Rotate the third name, leaving the two definitions unchanged.
    n = len(words)
    for i, a in enumerate(words):
        for d in range(1, n):
            choices = [z for z in range(1, n) if z != d]
            missing = choices[(d + cycle) % len(choices)]
            yield a, words[(i + d) % n], words[(i + missing) % n]


def blocks(seed, kind, cycle):
    task = "position" if kind == "P" else "value"
    for a, z, c in triples(names(seed, TRAIN), cycle):
        block = group(a, z, c, task)
        if kind in "KX":
            block = block[3:9]
        if kind in "KV":
            block = [q for q in block if q.answer != UNKNOWN]
        yield block


def stage(seed, kind, offset):
    n = {"P": 4, "D": 4, "V": 6, "K": 12, "X": 8}[kind]
    seq = []
    for j in range(offset, offset + n):
        groups = w.arrange(list(blocks(seed, kind, j)), seed, f"zaluko/{j}")
        seq.extend(chain.from_iterable(groups))
    assert len(seq) == STEPS * 24
    return [tuple(seq[i : i + 24]) for i in range(0, len(seq), 24)]


def training(seed, arm):
    mode, _ = ARMS[arm]
    curriculum = PLANS[mode]
    parts = [
        stage(
            seed,
            k,
            sum({"P": 4, "D": 4, "V": 6, "K": 12, "X": 8}[x] for x in curriculum[:i] if x == k),
        )
        for i, k in enumerate(curriculum)
    ]
    seq = list(chain.from_iterable(parts))
    if mode == "mixed":
        return w.arrange(seq, seed, "zaluko/shuffle")
    if mode == "combined":
        # Identical statements for both questions are in one batch.
        seq = []
        for i, j in ((0, 2), (1, 3)):
            for left, right in zip(parts[i], parts[j], strict=True):
                for start in (0, 12):
                    seq.append(left[start : start + 12] + right[start : start + 12])
    return seq


def panel(seed):
    train, new = names(seed, TRAIN), names(seed, NEW)
    result = {"train": []}
    for task in QUERY:
        # First four partners for each training name. This is a fixed probe
        # of seen names. Some missing-name queries may have been skipped.
        result["train"] += [
            group(a, z, c, task) for j, (a, z, c) in enumerate(triples(train)) if j % 23 < 4
        ]
        result[task] = [group(a, z, c, task) for a, z, c in triples(new)]
    result["single"] = [
        [w.Case(introduce(a, i) + ask("value", a), CATEGORY[i]) for i in CATEGORY] for a in new
    ]
    result["bare"] = [[w.Case(ask("value", a), UNKNOWN)] for a in new]
    result["category"] = [[w.Case(ask("value", i), v)] for i, v in CATEGORY.items()]
    return result


def settings(seed, arm):
    _mode, ticks = ARMS[arm]
    return w.recipe(seed, EPOCHS, core=32, degree=24, ticks=ticks, alphabet=ALPHABET) + [
        "--response-wait",
        str(3 - ticks),
    ]


def one(root, binary, arm, seed):
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        panel(seed),
        training(seed, arm),
        settings(seed, arm),
        EPOCHS,
        ALPHABET,
    )


def train(root, binary, jobs, arms=None, seeds=None):
    root.mkdir()
    arms = tuple(arms or ARMS)
    seeds = tuple(seeds or SEEDS)
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(seeds, arms)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "arms": arms,
            "seeds": seeds,
            "runs": [f.result() for f in futures],
        }


def evidence(rows, y):
    # The third question after each context asks about an unmentioned name.
    referred = [[q for i, q in enumerate(group) if i % 3 != 2] for group in rows]
    missing = [group[2::3] for group in rows]
    x = b.diagnostics(referred, y)
    absent = w.score(missing, y)
    x["missing"] = absent["exact"]
    x["rejected"] = absent["complete"]
    x["absent"] = absent["n"]
    x["full"] = w.score(rows, y)["complete"]
    x["refusals"] = sum(y[q.prompt] == UNKNOWN for q in chain.from_iterable(referred))
    for group in rows:
        for i in range(0, 12, 3):
            a, z, c = group[i : i + 3]
            x["same_first_second"] += y[a.prompt] == y[z.prompt]
            x["same_all"] += y[a.prompt] == y[z.prompt] == y[c.prompt]
    return x


def evaluate(groups, y):
    row = {}
    for task in QUERY:
        rows = groups[task]
        row[task] = evidence(rows, y)
    # Both task questions use exactly the same definitions.
    row["both"] = w.score(
        [a + z for a, z in zip(groups["value"], groups["position"], strict=True)], y
    )
    left, right = groups["train"][:96], groups["train"][96:]
    row["practice-value"] = evidence(left, y)
    row["practice-position"] = evidence(right, y)
    row["bare"] = w.score(groups["bare"], y)
    row["category"] = w.score(groups["category"], y)
    row["single"] = w.score(groups["single"], y)
    # With no definition, compare to both possible hidden classes, never
    # infer which class is true. Count abstentions separately.
    row["bare"]["hidden"] = sum(
        y[q.prompt] == v for q in chain.from_iterable(groups["bare"]) for v in CATEGORY.values()
    )
    assert row["bare"]["hidden"] + row["bare"]["exact"] <= len(groups["bare"])
    return row


def verify(data):
    take = {}
    plans = {}
    arms, seeds = data["arms"], data["seeds"]
    if not arms or len(set(arms)) != len(arms) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("empty or duplicated experimental cell")
    for (seed, arm), run in zip(product(seeds, arms), data["runs"], strict=True):
        groups = panel(seed)
        opts = settings(seed, arm)
        seq = training(seed, arm)
        b.check_run(data, run, arm, seed, seq, opts, EPOCHS, groups, ALPHABET)
        mode, _ticks = ARMS[arm]
        assert int(run["curve"][-1]["transitions"]) == 82 * STEPS * 24 * 4
        assert int(run["curve"][-1]["targets"]) == 2 * STEPS * 24 * 4
        assert plans.setdefault((seed, mode), run["train"]) == run["train"]
        if mode in ("mixed", "combined", "repeat"):
            ref = training(seed, "staged")
            assert Counter(chain.from_iterable(seq)) == Counter(chain.from_iterable(ref))
            if mode != "combined":
                assert Counter(seq) == Counter(ref)
        notes = [
            evaluate(groups, w.decode(o, b.questions(groups), ALPHABET))
            for o in run["observations"]
        ]
        take.setdefault(arm, []).append(notes)
    return take


def describe(data):
    print(
        "arm epoch position and value each known_hits, known_groups, missing_hits, all, same_all, practice_known. joint, single, category, bare_unknown, bare_hidden"
    )
    for arm, runs in verify(data).items():
        for i in range(EPOCHS):
            values = []
            for task in ("position", "value"):
                row = b.aggregate(runs, task, i)
                values.extend(row[k] for k in ("exact", "complete", "missing", "full", "same_all"))
                values.append(b.aggregate(runs, "practice-" + task, i)["complete"])
            print(
                arm,
                i + 1,
                *values,
                b.aggregate(runs, "both", i)["complete"],
                b.aggregate(runs, "single", i)["complete"],
                b.aggregate(runs, "category", i)["exact"],
                b.aggregate(runs, "bare", i)["exact"],
                b.aggregate(runs, "bare", i)["hidden"],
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
