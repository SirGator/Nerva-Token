"""Vary direct port coverage for new words without using any held-out spelling to learn the lexicon."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_plain_lexicon as t
import dialog_roles as r
import dialog_word_zaluko_hints as h

z = h.z
b = h.b
w = h.w
ARMS = {
    f"{kind}-{m}-t{k}": (kind, m, k)
    for k, m, kind in product(
        (1, 2), (32, 75, 42), ("double", "single", "shuffle", "staged", "paired")
    )
}
DEFAULT = [
    k
    for k, (kind, m, ticks) in ARMS.items()
    if (ticks == 1 and (m == 32 or kind in ("single", "double", "shuffle")))
    or (ticks == 2 and m == 32 and kind in ("double", "shuffle", "single"))
]


def source(seed, kind):
    return set(chain.from_iterable(h.singles(seed) if kind == "single" else z.blocks(seed, "K", 0)))


def prepare(seed, arm):
    kind, m, ticks = ARMS[arm]
    seq = h.training(seed, kind)
    forms = source(seed, kind)
    indices = t.selection(seq, forms)
    code = t.Code(z.ALPHABET, m, forms)
    settings = z.settings(seed, "value" if ticks == 1 else "value-2")
    settings[2] = str(m)
    return seq, indices, code, settings + ["--lexicon", "vocab.txt"]


def coverage(seed, code, usage):
    def describe(names):
        ids = [code.encode(x) for x in names]
        return (sum(map(len, ids)), sum(any(not usage[j] for j in word) for word in ids))

    return (*describe(z.names(seed, z.TRAIN)), *describe(z.names(seed, z.NEW)))


def one(root, binary, arm, seed):
    _, m, ticks = ARMS[arm]
    path = root / arm / str(seed)
    seq, indices, code, settings = prepare(seed, arm)
    groups = h.panel(seed)
    qs = b.questions(groups)
    rec = w.execute(path, binary, seq, z.EPOCHS, settings, lexicon=indices)
    words = z.names(seed, z.TRAIN) + z.names(seed, z.NEW) + [g[0].prompt for g in groups["value"]]
    info = t.inventory(binary, path, z.ALPHABET, m, words, code)
    obs = []
    for epoch in range(1, z.EPOCHS + 1):
        p, cost = w.freeze(binary, path, epoch)
        obs.append(dict(**t.predict(binary, p, qs, code, 3 - ticks), freeze=cost))
    row = dict(arm=arm, seed=seed, **rec, **info, observations=obs)
    code.audit(row, seq, z.EPOCHS, settings, indices)
    return row


def train(root, binary, jobs, arms=None, seeds=None):
    root.mkdir()
    arms = tuple(arms or DEFAULT)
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


def verify(data):
    arms, seeds = data["arms"], data["seeds"]
    assert arms and seeds and len(set(arms)) == len(arms) and len(set(seeds)) == len(seeds)
    take = {}
    plans = {}
    for (seed, arm), run in zip(product(seeds, arms), data["runs"], strict=True):
        assert (run["seed"], run["arm"]) == (seed, arm)
        kind, _m, ticks = ARMS[arm]
        seq, indices, code, settings = prepare(seed, arm)
        code.audit(run, seq, z.EPOCHS, settings, indices)
        assert plans.setdefault((seed, kind), run["train"]) == run["train"]
        groups = h.panel(seed)
        qs = b.questions(groups)
        held = z.names(seed, z.NEW)
        assert all(x not in q.prompt for q in set(chain.from_iterable(seq)) for x in held)
        xs = [
            h.evaluate(groups, t.decode(obs, code, qs, data["engine"], 3 - ticks))
            for obs in run["observations"]
        ]
        take[seed, arm] = (coverage(seed, code, run["counts"][0]), xs)
    return take


def describe(data):
    print(
        "seed arm ports train-length/inactive test-length/inactive transitions cells edges NLL one match missing copied paired full specific credit profiles familiar bare class two referred complete missing full"
    )
    for ((seed, arm), (cov, rows)), run in zip(verify(data).items(), data["runs"], strict=True):
        x = rows[-1]
        end = run["curve"][-1]
        print(
            seed,
            arm,
            len(run["vocab"]),
            *cov,
            *(end[k] for k in ("transitions", "neurons", "edges", "train_nll")),
            x["single"]["exact"],
            *(x["absent-single"][k] for k in ("exact", "copied", "paired")),
            *(x["consistent"][k] for k in ("complete", "specific", "credit", "profiles")),
            *(x[k]["exact"] for k in ("train", "bare", "category")),
            *(x["value"][k] for k in ("exact", "complete", "missing", "full")),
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
