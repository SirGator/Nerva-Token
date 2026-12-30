"""Learn to retain and replace an instruction at variable, progressively longer intervals."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_changing_rule as u

s, w, r = u.s, u.w, u.r
WIDTH = 12
# Each block of 10 lessons has the same number of cues within one stage.
STAGES = (
    (4, 4, 4, 4, 4, 4, 4, 4, 4, 4),
    (2, 2, 3, 3, 3, 3, 4, 4, 4, 4),
    (1, 1, 2, 2, 2, 2, 2, 3, 3, 4),
    (1, 1, 1, 1, 2, 2, 2, 2, 3, 4),
)
PLANS = ("stages", "shuffle", "distinct", "sparse")
# Number of afferents per input, use an existing slow compartment, initial gate.
MODELS = {
    "growth": (0, False, -1),
    "back4": (4, False, -1),
    "back12": (12, False, -1),
    "slow": (0, True, -1),
    "both": (4, True, -1),
    "plain": (4, False, -4),
}
ARMS = {f"{kind}-{plan}": (kind, plan) for plan, kind in product(PLANS, MODELS)}


def schedules(seed, updates=s.UPDATES, sparse=False):
    if updates % 40:
        raise ValueError("use four complete lesson blocks")
    for j in range(updates // 10):
        phase = 3 if sparse else 40 * j // updates
        counts = w.arrange(STAGES[phase], seed, f"stage-count/{j}")
        for i, k in enumerate(counts, start=10 * j):
            if phase == 0:
                at = (0, 3, 6, 9)
            else:
                at = (0, *sorted(w.arrange(range(1, WIDTH), seed, f"stage-cues/{i}")[: k - 1]))
            # Guarantee both the target and its counterfactual at every step.
            p = w.arrange(list(product(range(2), repeat=k - 1)), seed, f"stage-rule/{i}")[0]
            yield at, (0, *p)


def batches(seed, plan, updates=s.UPDATES):
    if plan not in PLANS:
        raise ValueError(plan)
    words = s.inputs(seed, "distinct" if plan == "distinct" else "repeat", updates)
    result = []
    for i, (at, roles) in enumerate(schedules(seed, updates, plan == "sparse")):
        row = words[i * WIDTH : (i + 1) * WIDTH]
        result.append(u.turns(row, at, roles) + u.turns(row, at, tuple(1 - x for x in roles)))
    if plan == "shuffle":
        return w.arrange(result, seed, "shuffled-spacing")
    return result


def settings(seed, spec):
    degree, slow, rec = MODELS[spec[0]]
    args = s.settings(seed, ("growth", "repeat", WIDTH))
    args[args.index("--cell-gate") + 1] = str(rec)
    if degree:
        args += ["--input-feedback", str(degree)]
    if slow:
        args += ["--slow-state", "0.95", "0.05", "-0.75"]
    return args


def train(root, binary, jobs, arms=ARMS, seeds=u.SEEDS):
    return u.train(root, binary, jobs, arms=arms, seeds=seeds, design=settings, series=batches)


def describe(source, arms=ARMS, seeds=u.SEEDS):
    return u.describe(source, arms, seeds, design=settings, series=batches)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(r.read(v.archive))
