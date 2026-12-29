"""Does a common reference context support unseen category co-occurrences?"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_category_pairs as p
import dialog_word_steps as w
import dialog_word_worlds as u

# The first half contains only XY conflicts. All late cases allow all assignments.
# Each character is one complete pass over 306 training pairs in the second half.
# T (two categories from M/N) is absent everywhere except the positive control.
PLAN = {
    "rare": "K" + 11 * "LR" + "K",
    "quarter": "KLLRKRRL" * 3,
    "third": "KLR" * 8,
    "half": "KLKR" * 6,
    "paired": "KLR" * 8,
    "shuffle": "KLR" * 8,
    "early": "K" * 8 + "LR" * 8,
    "late": "LR" * 8 + "K" * 8,
    "no-write": "KLR" * 8,
    "complete": "KLRT" * 6,
}
assert all(len(s) == 24 and s.count("L") == s.count("R") for s in PLAN.values())


def batches(seed, arm, groups):
    pre = b.batches_for([g[2:6] for g in groups["K-train"]], seed, "world/V/0", 2448)
    pattern = PLAN[arm]
    # The kth visit to K, L and R uses the same permutation of names.
    pool = {
        c: b.batches_for(groups[c + "-train"], seed, "class/late", 102 * pattern.count(c))
        for c in set(pattern)
    }
    if arm in ("third", "half", "quarter", "rare", "complete", "no-write"):
        # Interleave the entire pass by batch. No gradient ever averages across
        # different category pairs within a batch in these arms.
        period = {"third": 3, "half": 4, "quarter": 8, "rare": 24, "complete": 4, "no-write": 3}[
            arm
        ]
        pat = pattern[:period]
        assert pat * (24 // period) == pattern
        it = {k: iter(t) for k, t in pool.items()}
        late = [next(it[k]) for _ in range(2448 // period) for k in pat]
    elif arm == "paired":
        late = []
        for block in zip(*(pool[c] for c in "KLR"), strict=True):
            for i in range(0, 24, 8):
                late.append(tuple(chain.from_iterable(batch[i : i + 8] for batch in block)))
    elif arm == "shuffle":
        late = w.arrange([batch for c in "KLR" for batch in pool[c]], seed, "bridges/shuffle")
    elif arm in ("early", "late"):
        sides = [v for two in zip(pool["L"], pool["R"], strict=True) for v in two]
        late = pool["K"] + sides if arm == "early" else sides + pool["K"]
    else:
        raise ValueError(arm)
    return pre + late


def settings(seed, arm):
    opts = u.settings(seed)
    if arm == "no-write":
        opts[opts.index("--writes") + 1] = "0"
    return opts


def one(root, binary, arm, seed, world):
    groups = p.content(seed, world)
    return b.run_graph(
        root,
        binary,
        arm + "-" + world,
        seed,
        p.panel(groups),
        batches(seed, arm, groups),
        settings(seed, arm),
        u.EPOCHS,
        u.ALPHABET,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(one, root, binary, a, s, d) for a, s, d in product(PLAN, b.SEEDS, u.WORLDS)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    scores = p.verify_plan(data, PLAN, batches, settings)
    for seed, world in product(b.SEEDS, u.WORLDS):
        g = p.content(seed, world)
        ref = batches(seed, "third", g)[2448:]
        for arm, pattern in PLAN.items():
            late = batches(seed, arm, g)[2448:]
            if arm in ("early", "late", "shuffle", "no-write"):
                assert Counter(late) == Counter(ref)
            if arm == "paired":
                assert Counter(chain.from_iterable(late)) == Counter(chain.from_iterable(ref))
            if arm == "no-write":
                assert ref == late
            # 24 passes of 306 ordered pairs x 8 questions, frequency per family.
            totals = Counter(
                ("M" if q.prompt[2] in "MN" else "X") + ("M" if q.prompt[6] in "MN" else "X")
                for q in chain.from_iterable(late)
            )
            assert totals == Counter(
                {a[0] + z[0]: 2448 * pattern.count(k) for k, (a, z) in p.ROLES.items()}
            )
    return scores


def describe(data):
    p.print_metrics(verify(data), data)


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
