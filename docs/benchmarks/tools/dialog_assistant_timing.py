"""Measure joint answer quality at fixed token exposure and varied feedback timing."""

import argparse
from pathlib import Path

import dialog_assistant_joint as joint

trainer, t, b = joint.trainer, joint.t, joint.b
CLOCKS = {"all": (0, 0), "feedback1": (0, 1), "feedback2": (0, 2), "prepare3": (3, 0)}
LONG = ("json", "expression", "identifier")


def settings(arm, seed):
    args = trainer.recipe("all", seed)
    before, between = CLOCKS[arm]
    if before:
        args += ["--response-wait", before]
    if between:
        args += ["--output-wait", between]
    return args


def ticks(arm):
    before, between = CLOCKS[arm]
    return 2 * 9278208 + 301056 * before + (1396392 - 301056) * between


def scores(rows, ok):
    return {
        task: sum(hit for q, hit in zip(rows, ok, strict=True) if q.task == task)
        for task in t.TASKS
    }


def contrast(baseline, variant):
    diffs = {k: variant[k] - baseline[k] for k in t.TASKS}
    gain = sum(diffs[k] for k in LONG)
    other = sum(diffs.values()) - gain
    return gain, other, gain >= 36 and min(diffs[k] for k in LONG) >= -10 and other >= -24


def compare(folder, data, seed):
    results = {}
    main = folder / f"all-{seed}.json.gz"
    original = b.read(main)
    sections = b.panels(data)
    for arm in CLOCKS:
        run = original if arm == "all" else b.read(folder / f"{arm}-{seed}.json.gz")
        if (
            (run["arm"], run["seed"]) != (arm, seed)
            or any(
                run["meta"][k] != original["meta"][k]
                for k in ("engine_sha256", "training_sha256", "device")
            )
            or any(
                row[k] != ref[k]
                for row, ref in zip(run["curve"], original["curve"], strict=True)
                for k in ("update", "phase", "transitions", "targets")
            )
        ):
            raise ValueError("unmatched exposure")
        trainer.report(run, data, setup=settings)
        answers = run["stages"][-1]["answers"]
        flags = joint.summary(arm, sections, answers)
        results[arm] = scores(sections["pair"], flags["pair"])
        print(arm, "ticks", ticks(arm), "long", sum(results[arm][k] for k in LONG))
        if arm == "all":
            baseline = flags
        else:
            joint.transitions(arm, baseline, flags)
            print(arm, "gain", *contrast(results["all"], results[arm]))
    print("against preparation", contrast(results["prepare3"], results["feedback1"])[0] >= 24)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--seed", type=int, default=trainer.SEED)
    cli.add_argument("--arm", choices=tuple(CLOCKS)[1:])
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--train", type=Path)
    group.add_argument("--evaluate", type=Path)
    args = cli.parse_args()
    root = args.train or args.evaluate
    if root:
        if not args.arm or not args.binary or args.archive.exists():
            cli.error("specify --binary, --arm and a fresh destination")
        if args.train:
            trainer.learn(root, args.binary, args.arm, args.seed, args.data, setup=settings)
        b.save(
            args.archive,
            trainer.examine(root, args.binary, args.arm, args.seed, args.data, setup=settings),
        )
    if args.archive.is_dir():
        compare(args.archive, args.data, args.seed)
    else:
        trainer.report(b.read(args.archive), args.data, True, setup=settings)
