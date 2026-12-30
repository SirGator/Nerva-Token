"""Measure late selection across matched time courses, including the two-tick control."""

import argparse
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_serial_selection as x

r, w, b = x.r, x.w, x.b
BASE = Path(__file__).resolve().parents[1] / "dialog-words/serial-selection.json.gz"
CLOCKS = {
    # silent ticks between prompt symbols, after the digit, after each emitted symbol
    "input": (1, 1, 0),
    "decide": (1, 2, 0),
    "short": (0, 2, 0),
    "longer": (0, 3, 0),
    "feedback": (0, 2, 2),
    "spaced": (1, 2, 2),
}
ARMS = tuple(CLOCKS)[1:]


def timing(arm):
    before, after, out = CLOCKS[arm]
    args = ["--input-pauses", "even", "7", "1"] if before else []
    args += ["--response-wait", str(after)]
    if out:
        args += ["--output-wait", str(out)]
    return args, before


def ticks(arm):
    before, after, out = CLOCKS[arm]
    return 11 + 7 * before + after + 3 * out


def settings(seed, arm):
    return w.recipe(seed, x.EPOCHS, core=32, degree=24, ticks=1) + timing(arm)[0]


def direct(seed):
    p = x.parts(seed, "late")
    return p, x.batches(p, seed, "direct")


def one(root, binary, arm, seed):
    p, batches = direct(seed)
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        x.pool(p),
        batches,
        settings(seed, arm),
        x.EPOCHS,
        input_wait=CLOCKS[arm][0],
    )


def saved(root, engine, arm, seed, resume, run):
    dest = root / arm / str(seed)
    if resume and dest.exists():
        record = r.read(dest / "measurements.json.gz")
        if (record["arm"], record["seed"]) != (arm, seed) or w.engines.digest(
            dest / "model.nvt"
        ) != record["final"]:
            raise ValueError("incompatible measurement")
        for i, obs in enumerate(record["observations"], 1):
            if obs["engine_sha256"] != w.engines.digest(engine) or obs[
                "sha256"
            ] != w.engines.digest(dest / f"{i}.nvt"):
                raise ValueError("incompatible snapshot")
        return record
    with tempfile.TemporaryDirectory(dir=root, prefix=".trial-") as tmp:
        result = run(Path(tmp), engine, arm, seed)
        working = Path(tmp) / arm / str(seed)
        r.write(working / "measurements.json.gz", result)
        dest.parent.mkdir(exist_ok=True)
        working.rename(dest)
        print("saved", arm, seed, flush=True)
        return result


def train(root, engine, jobs, resume, *, arms=ARMS, seeds=x.SEEDS, run=one):
    root.mkdir(exist_ok=resume)
    with ThreadPoolExecutor(jobs) as worker:
        tasks = [
            worker.submit(saved, root, engine, a, s, resume, run) for s, a in product(seeds, arms)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(engine),
            "runs": [t.result() for t in tasks],
        }


def summarize(p, y):
    known = x.score(p["known"], y)
    novel = x.score(p["novel"], y)
    novel["known"] = known["complete"]
    novel["known_first"] = known["first"]
    novel["known_second"] = known["second"]
    return novel


def observations(run, p):
    qs = b.questions(x.pool(p))
    return [summarize(p, w.decode(obs, qs)) for obs in run["observations"]]


def verify(data, base):
    if data["version"] != 1 or base["version"] != 1 or data["engine"] != base["engine"]:
        raise ValueError("different engine or incompatible archive")
    rows = {a: [] for a in CLOCKS}
    original = [r for r in base["runs"] if r["arm"] == "late-direct"]
    if len(original) != len(x.SEEDS):
        raise ValueError("incomplete controls")
    trials = iter(data["runs"])
    for seed, ref in zip(x.SEEDS, original, strict=True):
        p, batches = direct(seed)
        for arm in CLOCKS:
            if arm == "input":
                run = ref
                tag = "late-direct"
            else:
                run = next(trials, None)
                tag = arm
            if run is None or any(run[k] != ref[k] for k in ("seed", "train", "plan")):
                raise ValueError("schedule or starting point changed")
            b.check_run(
                data,
                run,
                tag,
                seed,
                batches,
                settings(seed, arm),
                x.EPOCHS,
                x.pool(p),
                input_wait=CLOCKS[arm][0],
            )
            rows[arm].append(observations(run, p))
    if next(trials, False) is not False:
        raise ValueError("extra trial")
    return rows


def partial(first, second):
    return sum(first) >= 3540 and sum(n >= 708 for n in first) >= 3 and second >= 6910


def describe(arm, runs):
    final = [v[-1] for v in runs]
    stats = sum(final, Counter())
    full = [v["complete"] for v in final]
    first = [v["first"] for v in final]
    print(arm, "full", full, "first", first, "second", [v["second"] for v in final])
    print(
        arm,
        "totals",
        *[
            stats[k]
            for k in (
                "first",
                "second",
                "complete",
                "known",
                "known_first",
                "known_second",
                "changed_start",
                "selected_start",
                ("first_unique", 1),
                "both",
            )
        ],
        "criteria",
        x.assess(full, stats["known"]),
        partial(first, stats["second"]),
    )
    print(arm, "by epoch", *[sum(v["complete"] for v in t) for t in zip(*runs, strict=True)])


def report(data):
    for arm, runs in verify(data, r.read(BASE)).items():
        describe(arm, runs)
        print(arm, "ticks", ticks(arm) * 113280)
    w.costs(data["runs"])


def main(review=report, **options):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--resume-grid", action="store_true")
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(
            args.archive, train(args.train, args.binary, args.jobs, args.resume_grid, **options)
        )
    review(r.read(args.archive))


if __name__ == "__main__":
    main()
