"""Disentangle changes of identity from changes of order in invented names."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, permutations, product
from pathlib import Path

import dialog_word_neighbors as n
from dialog_word_shortcuts import bag

x, t, h, z, w, r = n.x, n.t, n.h, n.z, n.w, n.r
OFF = (
    (1, 3),
    (1, 4),
    (2, 3),
    (2, 5),
    (3, 1),
    (3, 2),
    (3, 4),
    (3, 5),
    (4, 1),
    (4, 3),
    (5, 2),
    (5, 3),
)
# Each half presents 61 other choices and nine repetitions of five close foils.
# The same batches are used to compare early/late and interleaving.
ARMS = ("changes", "order", "early", "late", "mix", "shuffle", "plastic", "none")
HALF = 1908


def words(seed):
    train = z.names(seed, OFF)
    ref = z.names(seed, z.NEW)
    extra = ("".join(q).capitalize() for q in permutations(z.SYLLABLES, 3))
    held = ref + [q for q in extra if q not in train and q not in ref]
    if set(map(bag, train)) & set(map(bag, held)):
        raise ValueError("permutation of held name in training")
    return train, held


def relation(a, b):
    if a == b:
        return "match"
    if bag(a) == bag(b):
        return "order"
    return "changes" if len(x.distance(a, b)) == 1 else "other"


def half(seed, kind, part):
    train, _ = words(seed)
    groups = []
    # Distinct half identities keep the same bare prompts and exposure counts.
    label = f"order/{part}"
    for j, a in enumerate(train):
        choices = {k: [c for c in train if relation(a, c) == k] for k in ("other", kind)}
        assert len(choices[kind]) == 5 and len(choices["other"]) == 61
        seq = w.arrange(choices["other"] + choices[kind] * 9, seed, label + "/contrasts/" + a)
        skip = set()
        for i in range(2):
            order = w.arrange(range(106), seed, label + f"/bare/{i}/" + a)
            skip.update(2 * k + i for k in order[: 13 + int(j % 4 == part * 2 + i)])
        for k, c in enumerate(seq):
            cases = []
            for i, animal in enumerate(z.CATEGORY):
                q = (
                    w.Case(z.ask("value", c), z.UNKNOWN)
                    if 2 * k + i in skip
                    else h.hint(a, c, animal)
                )
                cases.extend((h.hint(a, a, animal), h.hint(c, c, animal), q))
            groups.append(tuple(cases))
    out = w.arrange(groups, seed, label + "/batches")
    return [tuple(chain.from_iterable(out[j : j + 4])) for j in range(0, len(out), 4)]


def prepare(seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    train, held = words(seed)
    a = half(seed, "order" if arm == "order" else "changes", 0)
    b = half(seed, "changes" if arm == "changes" else "order", 1)
    assert len(a) == len(b) == HALF
    if arm == "early":
        seq = b + a
    elif arm in ("mix", "plastic", "none"):
        seq = list(chain.from_iterable(zip(a, b, strict=True)))
    elif arm == "shuffle":
        seq = w.arrange(a + b, seed, "order/shuffle")
    else:
        seq = a + b
    forms = {h.hint(k, k, i) for k in train for i in z.CATEGORY}
    code = t.Code(z.ALPHABET, n.MERGES, forms)
    assert all(len(code.encode(k)) == 3 for k in train + held)
    indices = t.selection(seq, forms)
    opts = w.recipe(
        seed,
        z.EPOCHS,
        core=32,
        degree=24,
        ticks=1,
        plastic=arm == "plastic",
        writes=0 if arm == "none" else 0.65,
        alphabet=z.ALPHABET,
    )
    opts[2] = str(n.MERGES)
    return seq, opts + ["--response-wait", "2", "--lexicon", "vocab.txt"], code, indices


def one(root, binary, arm, seed, *, design=prepare):
    path = root / arm / str(seed)
    seq, opts, code, indices = design(seed, arm)
    wait = int(opts[opts.index("--response-wait") + 1]) if "--response-wait" in opts else 0
    epochs = int(opts[0])
    row = w.execute(path, binary, seq, epochs, opts, lexicon=indices)
    train, names = words(seed)
    info = t.inventory(binary, path, z.ALPHABET, n.MERGES, train + names, code)
    obs = []
    qs = n.probes(names)
    for epoch in range(1, epochs + 1):
        file, cost = w.freeze(binary, path, epoch)
        obs.append(dict(**t.predict(binary, file, qs, code, wait), freeze=cost))
    run = dict(arm=arm, seed=seed, **row, **info, observations=obs)
    code.audit(run, seq, epochs, opts, indices)
    r.write(path / "measurements.json.gz", run)
    return run


def train(root, binary, jobs, arms=ARMS, seeds=z.SEEDS, *, design=prepare):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(one, root, binary, a, s, design=design) for s, a in product(seeds, arms)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "arms": tuple(arms),
            "seeds": tuple(seeds),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    return n.verify_design(data, prepare, words, {"changes", "order"}, full=True)


def describe(data, *, audit=verify):
    from dialog_train import loss_field

    rows = audit(data)
    label = (
        "training-loss"
        if any("--contrast-prefix" in v["settings"] for v in data["runs"])
        else "nll"
    )
    print(
        f"seed arm complete-now-per-epoch full-joint bare matched missing order_bad suffix_bad order_n minimal-errors blind1 blind2 blind3 blind-order credit {label}"
    )
    for ((seed, arm), stages), run in zip(rows.items(), data["runs"], strict=True):
        _, m, _, sel, _ = stages[-1]
        print(
            seed,
            arm,
            *(s[1]["complete"] for s in stages),
            *(
                m[k]
                for k in (
                    "joint",
                    "bare",
                    "matched",
                    "missing",
                    "order_bad",
                    "order_last_two_bad",
                    "order_n",
                )
            ),
            sum(m[k + "-n"] - m[k] for k in ("near1", "near2", "near3")),
            *(m[k] for k in ("blind1", "blind2", "blind3", "blind_order")),
            round(float(sel["credit"]), 2),
            run["curve"][-1][loss_field(run["settings"])],
        )
    print(
        "arm n complete joint bare matched missing order_bad suffix_bad order_n minimal-errors minimal_n"
    )
    for arm in data["arms"]:
        total = sum((rows[s, arm][-1][1] for s in data["seeds"]), Counter())
        print(
            arm,
            *(
                total[k]
                for k in (
                    "n",
                    "complete",
                    "joint",
                    "bare",
                    "matched",
                    "missing",
                    "order_bad",
                    "order_last_two_bad",
                    "order_n",
                )
            ),
            sum(total[k + "-n"] - total[k] for k in ("near1", "near2", "near3")),
            sum(total[k + "-n"] for k in ("near1", "near2", "near3")),
        )
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive))
