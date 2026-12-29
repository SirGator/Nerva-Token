"""Vary exposure to the parts of a word in one and the same direct graph."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_zaluko_ports as p

t = p.t
h = p.h
z = p.z
b = p.b
w = p.w
# One pass presents all 552 groups of six in the same order for each arm.
PASSES = 32
BATCHES = 138
PLANS = {
    "whole": "F" * 32,
    "three": "S" * 32,
    "two": "M" * 32,
    "short-first": "S" * 16 + "M" * 16,
    "short-last": "M" * 16 + "S" * 16,
    "alternate": "SM" * 16,
    "partial": "SF" * 16,
    "all": "SMFM" * 8,
    "grow": "S" * 8 + "M" * 16 + "F" * 8,
    "review": "SFMF" * 8,
}


def levels(code, words):
    # Derive the two alternative training encodings using only the training names.
    # Choose the earliest maximum count. For the long form apply every learned rule.
    def cap(target):
        return max(
            range(len(code.rules) + 1),
            key=lambda j: sum(len(code.encode(n, j)) == target for n in words),
        )

    return {"F": len(code.rules), "S": cap(3), "M": cap(2)}


def prepare(seed, arm):
    seq, indices, code, cfg = p.prepare(seed, "single-75-t1")
    caps = levels(code, z.names(seed, z.TRAIN))
    assert len(seq) == BATCHES * PASSES
    limits = "".join(f"{caps[k]}\n" * (BATCHES * 24) for k in PLANS[arm])
    return seq, indices, code, cfg + ["--prompt-merges", "limits.txt"], limits


def one(root, binary, arm, seed):
    path = root / arm / str(seed)
    seq, indices, code, settings, limits = prepare(seed, arm)
    groups = h.panel(seed)
    qs = b.questions(groups)
    rec = w.execute(path, binary, seq, z.EPOCHS, settings, lexicon=indices, limits=limits)
    words = (
        z.names(seed, z.TRAIN)
        + z.names(seed, z.NEW)
        + [q.prompt for q in chain.from_iterable(groups["single"])]
    )
    info = t.inventory(binary, path, z.ALPHABET, 75, words, code, variable=True)
    obs = []
    for epoch in range(1, z.EPOCHS + 1):
        m, cost = w.freeze(binary, path, epoch)
        obs.append(dict(**t.predict(binary, m, qs, code, 2), freeze=cost))
    row = dict(arm=arm, seed=seed, **rec, **info, observations=obs)
    code.audit(row, seq, z.EPOCHS, settings, indices, limits)
    r.write(path / "measurements.json.gz", row)
    return row


def train(root, binary, jobs, arms=None, seeds=None):
    root.mkdir()
    arms = tuple(arms or PLANS)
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
    assert data["version"] == 1
    assert arms and seeds and len(set(arms)) == len(arms) and len(set(seeds)) == len(seeds)
    take = {}
    plans = {}
    counts = {}
    for (seed, arm), run in zip(product(seeds, arms), data["runs"], strict=True):
        assert (run["seed"], run["arm"]) == (seed, arm)
        seq, indices, code, settings, limits = prepare(seed, arm)
        code.audit(run, seq, z.EPOCHS, settings, indices, limits)
        plan = run["train"], run["plan"], run["vocab"], run["counts"][1], run["lexicon"]
        assert plans.setdefault(seed, plan) == plan
        key = seed, tuple(sorted(Counter(PLANS[arm]).items()))
        assert counts.setdefault(key, run["counts"]) == run["counts"]
        groups = h.panel(seed)
        qs = b.questions(groups)
        rows = [
            h.evaluate(groups, t.decode(obs, code, qs, data["engine"], 2))
            for obs in run["observations"]
        ]
        take[seed, arm] = (p.coverage(seed, code, run["counts"][0]), rows)
    return take


def compare_original(data, original):
    reference = {(v["seed"], v["arm"]): v for v in original["runs"]}
    checked = 0
    for v in data["runs"]:
        if v["arm"] != "whole":
            continue
        row = reference[v["seed"], "single-75-t1"]
        for key in ("train", "plan", "vocab", "counts", "lexicon", "final"):
            assert row[key] == v[key], key
        for a, b in zip(row["observations"], v["observations"], strict=True):
            for key in ("sha256", "questions", "ids"):
                assert a[key] == b[key], key
        checked += 1
    if not checked:
        raise ValueError("missing whole-word control")
    print("unchanged", checked, "runs")


def describe(data):
    print(
        "seed arm ports unsupported/train-new transitions neurons edges NLL match absent complete/epoch specific credit bare training"
    )
    for ((seed, arm), (cov, rows)), run in zip(verify(data).items(), data["runs"], strict=True):
        x = rows[-1]
        end = run["curve"][-1]
        print(
            seed,
            arm,
            len(run["vocab"]),
            cov[1],
            cov[3],
            *(end[k] for k in ("transitions", "neurons", "edges", "train_nll")),
            x["single"]["exact"],
            x["absent-single"]["exact"],
            *(v["consistent"]["complete"] for v in rows),
            x["consistent"]["specific"],
            x["consistent"]["credit"],
            x["bare"]["exact"],
            x["train"]["exact"],
        )
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--original", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--arms", nargs="+", choices=PLANS)
    cli.add_argument("--seeds", nargs="+", type=int)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs, args.arms, args.seeds)
        r.write(args.archive, d)
    data = r.read(args.archive)
    describe(data)
    if args.original:
        compare_original(data, r.read(args.original))
