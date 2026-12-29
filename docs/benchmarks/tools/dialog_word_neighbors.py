"""Train distinctions at each syllable position with the exact same port exposure."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_foils as x

t, h, z, w = x.t, x.h, x.z, x.w
# One alternative at each of the three positions for every anchor.
OFF = ((1, 3), (1, 4), (2, 1), (2, 4), (4, 1), (4, 3))
ARMS = ("uniform", "late", "early", "mix", "shuffle", "plastic")
HALF = 1890
MERGES = 31


def words(seed):
    train = z.names(seed, OFF)
    ref = z.names(seed, z.NEW)
    extra = ("".join(q).capitalize() for q in permutations(z.SYLLABLES, 3))
    return train, ref + [q for q in extra if q not in train and q not in ref]


def half(seed, kind):
    train, _ = words(seed)
    near = kind == "near"
    cycles = 70 if near else 6
    label = "neighbors/" + kind
    groups = [[] for _ in range(cycles)]
    for j, a in enumerate(train):
        others = [c for c in train if c != a and (not near or len(x.distance(a, c)) == 1)]
        assert len(others) * cycles == 210
        if near:
            assert {x.distance(a, c) for c in others} == {(0,), (1,), (2,)}
        # Match exactly which defining names and animal labels disappear when
        # turning 1/8 of the negative queries into a question without context.
        animal1, animal2 = z.CATEGORY
        want = 26 + int(j % 4 == 1)
        # 26/27 omissions per animal and 945 omissions per animal across all names.
        order = w.arrange(range(210), seed, label + "/animal1/" + a)
        skip = {2 * i for i in order[:want]}
        order = w.arrange(range(210), seed, label + "/animal2/" + a)
        skip.update(2 * i + 1 for i in order[: 26 + int(j % 4 == 3)])
        n = 0
        for period, g in enumerate(groups):
            for c in w.arrange(others, seed, f"{label}/{period}/{a}"):
                cases = []
                for animal in (animal1, animal2):
                    q = w.Case(z.ask("value", c), z.UNKNOWN) if n in skip else h.hint(a, c, animal)
                    cases.extend((h.hint(a, a, animal), h.hint(c, c, animal), q))
                    n += 1
                g.append(tuple(cases))
    out = []
    for i, period in enumerate(groups):
        shuffled = w.arrange(period, seed, f"{label}/{i}")
        out.extend(
            tuple(chain.from_iterable(shuffled[j : j + 4])) for j in range(0, len(shuffled), 4)
        )
    assert len(out) == HALF
    return out


def prepare(seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    train, held = words(seed)
    a = half(seed, "base")
    c = half(seed, "uniform" if arm == "uniform" else "near")
    if arm == "early":
        seq = c + a
    elif arm == "mix":
        seq = list(chain.from_iterable(zip(a, c, strict=True)))
    elif arm == "shuffle":
        seq = w.arrange(a + c, seed, "neighbors/shuffle")
    else:
        seq = a + c
    forms = {h.hint(k, k, i) for k in train for i in z.CATEGORY}
    code = t.Code(z.ALPHABET, MERGES, forms)
    assert all(len(code.encode(n)) == 3 for n in train + held)
    indices = t.selection(seq, forms)
    opts = w.recipe(
        seed, z.EPOCHS, core=32, degree=24, ticks=1, plastic=arm == "plastic", alphabet=z.ALPHABET
    )
    opts[2] = str(MERGES)
    return seq, opts + ["--response-wait", "2", "--lexicon", "vocab.txt"], code, indices


def probes(names):
    return (
        [h.hint(a, c, animal) for a, animal, c in product(names, z.CATEGORY, names)]
        + [w.Case(z.ask("value", a), z.UNKNOWN) for a in names]
        + [w.Case(z.ask("value", a), v) for a, v in z.CATEGORY.items()]
    )


def one(root, binary, arm, seed):
    path = root / arm / str(seed)
    seq, opts, code, indices = prepare(seed, arm)
    row = w.execute(path, binary, seq, z.EPOCHS, opts, lexicon=indices)
    train, names = words(seed)
    info = t.inventory(binary, path, z.ALPHABET, MERGES, train + names, code)
    obs = []
    for epoch in x.STAGES:
        file, cost = w.freeze(binary, path, epoch)
        qs = probes(names if epoch == z.EPOCHS else names[:12])
        obs.append(dict(**t.predict(binary, file, qs, code, 2), freeze=cost))
    run = dict(arm=arm, seed=seed, **row, **info, observations=obs)
    code.audit(run, seq, z.EPOCHS, opts, indices)
    r.write(path / "measurements.json.gz", run)
    return run


def train(root, binary, jobs, arms=ARMS, seeds=z.SEEDS):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(seeds, arms)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "arms": tuple(arms),
            "seeds": tuple(seeds),
            "runs": [f.result() for f in futures],
        }


def verify_design(data, design, split, unmatched, *, full=False):
    import dialog_word_shortcuts as shortcuts

    arms, seeds = data["arms"], data["seeds"]
    assert (
        data["version"] == 1
        and arms
        and seeds
        and len(set(arms)) == len(arms)
        and len(set(seeds)) == len(seeds)
    )
    take = {}
    exposure = {}
    plans = {}
    for (seed, arm), run in zip(product(seeds, arms), data["runs"], strict=True):
        assert (run["seed"], run["arm"]) == (seed, arm)
        seq, opts, code, indices = design(seed, arm)
        epochs = int(opts[0])
        code.audit(run, seq, epochs, opts, indices)
        same = run["vocab"], run["counts"]
        assert exposure.setdefault(seed, same) == same
        if arm not in unmatched:
            assert plans.setdefault(seed, Counter(seq)) == Counter(seq)
        seen, names = split(seed)
        assert len(set(seen + names)) == len(seen) + len(names) == 120
        assert all(
            q.prompt.split(" ")[1] in seen or q.prompt.startswith(z.QUERY["value"])
            for q in set(chain.from_iterable(seq))
        )
        assert all(q.prompt.split(" ")[-1][:-1] in seen for q in set(chain.from_iterable(seq)))
        rows = []
        for epoch, obs in enumerate(run["observations"], 1):
            current = names if full or epoch == epochs else names[:12]
            wait = int(opts[opts.index("--response-wait") + 1]) if "--response-wait" in opts else 0
            y = t.decode(obs, code, probes(current), data["engine"], wait)
            ref = x.evaluate(names[:12], names[:12], y)
            main = x.evaluate(current, current, y)
            main.update(shortcuts.order_effects(current, y, main["specific"]))
            sig = shortcuts.distances(current, y)
            assert sig["123"] == 2 * len(current) ** 2 - main["matched"] - main["missing"]
            sel = h.selectivity(
                {"single": [[h.hint(a, a, i) for i in z.CATEGORY] for a in current]}, y
            )
            assert sel["specific"] == main["specific"]
            rows.append(
                (ref, main, sig, sel, sum(y[z.ask("value", a)] == v for a, v in z.CATEGORY.items()))
            )
        take[seed, arm] = rows
    return take


def verify(data):
    return verify_design(data, prepare, words, {"uniform"})


def describe(data):
    take = verify(data)
    print(
        "seed arm 12-at-epochs match missing complete joint bare category near1/2/3 selective-credit nearest-rule errors nll swaps-wrong suffix-rule-errors"
    )
    for ((seed, arm), rows), run in zip(take.items(), data["runs"], strict=True):
        _, main, sig, sel, c = rows[-1]
        print(
            seed,
            arm,
            *(stage[0]["complete"] for stage in rows),
            *(main[k] for k in ("matched", "missing", "complete", "joint", "bare")),
            c,
            *(f"{main[k]}/{main[k + '-n']}" for k in ("near1", "near2", "near3")),
            round(float(sel["credit"]), 2),
            min(sig, key=sig.get),
            min(sig.values()),
            run["curve"][-1]["train_nll"],
            main["order_bad"],
            main["suffix_error"],
        )
    for arm in data["arms"]:
        total = sum((take[seed, arm][-1][1] for seed in data["seeds"]), Counter())
        print(
            arm,
            *(
                total[k]
                for k in (
                    "n",
                    "matched",
                    "missing",
                    "complete",
                    "joint",
                    "bare",
                    "near1",
                    "near2",
                    "near3",
                    "order_bad",
                    "blind1",
                    "blind2",
                    "blind3",
                    "blind_order",
                )
            ),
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
