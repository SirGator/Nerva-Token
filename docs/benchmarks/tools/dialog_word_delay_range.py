"""Does timing robustness extend to wider intervals without changing the model?"""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_delay_parameters as a

t, r = a.t, a.r
PLANS = {
    "short": t.WIDE,
    "medium": (0, 4, 8, 8, 12, 16),
    "long": (0, 8, 16, 16, 24, 32),
    "wide": (0, 2, 4, 6, 8, 12, 16, 24, 32, 32, 64, 64),
}
# Delays are real network ticks. The model receives no cue about duration.
SETUPS = {
    "r4": (-4, 8, -0.5),
    "r5": (-5, 8, -0.5),
    "r6": (-6, 8, -0.5),
    "r7": (-7, 8, -0.5),
    "r8": (-8, 8, -0.5),
    "r10": (-10, 8, -0.5),
    "r8a12": (-8, 12, -0.5),
    "r10a12": (-10, 12, -0.5),
    "r6c": (-6, 8, -1.5),
    "r8c": (-8, 8, -1.5),
}
ARMS = {f"{clock}-{k}": ("within", 2, PLANS[clock], 1) for clock, k in product(PLANS, SETUPS)}


def plan(seed, arm):
    groups, seq, opts = t.setup(seed, ARMS[arm])
    i = opts.index("--cell-gate") + 1
    opts[i : i + 3] = map(str, SETUPS[arm.split("-")[1]])
    return groups, seq, opts


def train(root, binary, jobs):
    return t.train(root, binary, jobs, arms=ARMS, design=plan)


def analyze(data, prior):
    controls = {(run["seed"], run["arm"]): run for run in prior["runs"]}
    ref = {"short-r4": "spread-learn", "short-r6": "spread-more"}
    for run in data["runs"]:
        other = controls[run["seed"], ref.get(run["arm"], "spread-learn")]
        if any(run[key] != other[key] for key in ("train", "plan")):
            raise ValueError("unmatched data")
        if run["arm"] in ref and (
            run["final"] != other["final"] or run["timed"]["records"] != other["timed"]["records"]
        ):
            raise ValueError("shared trajectories differ")
    by, across = t.score(data, ARMS, design=plan)
    print("ranges budget n0 n8 n16 n32 n64 joint_8 joint_12 joint_16 joint_32 joint_64")
    for name, cfg in ARMS.items():
        print(
            "range",
            name,
            t.budget(cfg),
            *(sum(len(by[s, name, n, "intact"]) for s in t.SEEDS) for n in (0, 8, 16, 32, 64)),
            *(
                sum(
                    len(
                        set.intersection(
                            *(by[s, name, n, "intact"] for n in t.d.DELAYS if n <= top)
                        )
                    )
                    for s in t.SEEDS
                )
                for top in (8, 12, 16, 32, 64)
            ),
        )
    return by, across


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a new archive")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    analyze(r.read(v.archive), r.read(v.archive.with_name("delay-parameters.json.gz")))
