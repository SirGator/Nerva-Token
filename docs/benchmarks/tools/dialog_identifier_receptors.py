"""Reallocate recurrent synapses to the input neurons in the dual-ending task."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import dialog_identifier_endings as p

r = p.r
COUNTS = (0, 1, 2, 3, 4, 6)


def recipe(seed, count):
    if count not in COUNTS:
        raise ValueError("unscheduled input feedback")
    return p.recipe(seed) + (["--input-feedback", count] if count else [])


def fit(root, binary, count, seed):
    p.prepare(root, binary, "mix")
    path = p.base.jobs.train(root, recipe(seed, count), binary=binary, device=0, checkpoint_every=9)
    args = SimpleNamespace(
        arm="mix", ticks=2, seed=seed, response_wait=0, binary=binary, device=0, plain=False
    )
    obs = p.capture(args, path)
    obs["receptors"] = count
    return obs


def verify(obs):
    block = obs["endings"]
    if (block["arm"], block["ticks"], block["wait"], block["metadata"]["device"]) != (
        "mix",
        2,
        0,
        0,
    ):
        raise ValueError("unexpected task, period or device")
    settings = recipe(block["seed"], obs["receptors"])
    stats = p.verify(obs, settings=settings)
    common = [p.p.grade(q, y) for q, y in zip(p.base.prompts(), obs["records"], strict=True)]
    return stats, sum(g["correct"] for g in common)


def describe(obs):
    scores, common = verify(obs)
    b = obs["endings"]
    m, c = b["metadata"], b["curve"][-1]
    print(
        "train",
        obs["receptors"],
        b["seed"],
        c["update"],
        c["transitions"],
        c["targets"],
        c["train_nll"],
        c["neurons"],
        c["edges"],
        m["elapsed_s"],
        m["cpu_s"],
        m["peak_rss_kib"],
        m["sampled_peak_mib"],
    )
    print("epoch view correct pairs names op number")
    for epoch, studies in scores.items():
        for key, z in studies.items():
            print(epoch, key, *(z.get(i, "-") for i in ("correct", "both", "name", "op", "number")))
    print("common", common, len(obs["records"]))
    parts = [obs, *b["trajectory"]]
    print(
        "test s cpu KiB",
        sum(u["elapsed_s"] for u in parts),
        sum(u["cpu_s"] for u in parts),
        max(u["peak_rss_kib"] for u in parts),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--count", type=int, choices=COUNTS)
    cli.add_argument("--seed", type=int, default=16464)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.count is None or args.archive.exists():
            cli.error("specify --binary, --count and a new archive")
        r.write(args.archive, fit(args.train, args.binary, args.count, args.seed))
    describe(r.read(args.archive))
