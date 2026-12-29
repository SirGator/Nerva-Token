"""Same data and graph. Compare singles, selector pairs and four-way groups."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import statistics

import dialog_roles as r

ORDERS = ("mixed", "cues", "square")
LONG = (*r.STEPS, 2040)


def one(root, binary, order, steps, seed):
    dest = root / str(steps[-1]) / order
    dest.mkdir(parents=True, exist_ok=True)
    return r.execute(dest, binary, seed, "balanced", "full", steps, (order, str(steps[-1])))


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, order, steps, seed)
                   for steps in (r.STEPS, LONG) for order in ORDERS for seed in r.SEEDS]
        return dict(version=1, runs=[f.result() for f in futures])


def prefix(run, limit):
    curve = [{k: v for k, v in row.items() if k != "seconds"} for row in run["curve"]
             if row["update"] <= limit]
    return curve, [(row["sha256"], row["generated"])
                   for row, step in zip(run["replay"], LONG[1:]) if step <= limit]


def validate(data, original):
    base = {run["seed"]: run for run in r.group(original["runs"], "balanced", "full")}
    early = {}
    seen = set()
    for run in data["runs"]:
        seed = run["seed"]
        _, _, kind, mode, order, duration = run["command"]
        steps = r.STEPS if duration == "480" else LONG
        end = steps[-1]
        assert run["command"] == ["roles", str(seed), "balanced", "full", order, str(end)]
        key = (seed, order, end)
        assert key not in seen
        seen.add(key)
        t = r.controls(run, steps)
        assert prefix(run, 120) == prefix(base[seed], 120)
        if end == 480:
            early[seed, order] = run
            if order == "mixed":
                assert run["scores"] == base[seed]["scores"]
                assert prefix(run, 480) == prefix(base[seed], 480)
        else:
            short = early[seed, order]
            assert prefix(run, 480) == prefix(short, 480)
            assert t[480, "intact"] == r.index(short)[480, "intact"]
        assert len(run["curve"]) == end // 30
        for row in run["curve"]:
            step = row["update"]
            assert row["targets"] == 12*step and row["transitions"] == 24*step + 12*max(0, step-120)
            assert row["cells"] == 48 and row["edges"] == 400
            if step > 240:
                assert row["phase"] == "FineTuning"
    assert seen == set(r.product(r.SEEDS, ORDERS, (480, 2040)))


def report(runs, steps, pairs=r.HELD, train_pairs=r.BALANCED):
    tables = [r.index(run, steps) for run in runs]
    end = steps[-1]
    direct = [t[end, "intact"] for t in tables]
    tot = [r.evaluate(z, pairs) for z in direct]
    held = r.combine(tot)
    known = r.combine([r.evaluate(z, train_pairs) for z in direct])
    uncued = sum(r.winner(z[q]) == q[0] for z in direct for q in r.orientations(pairs))
    print("loss", round(statistics.mean(run["curve"][-1]["loss"] for run in runs), 5),
          "train", known["strict"], known["complete"], "held", held["strict"], held["both"], held["complete"],
          "by seed", [item["complete"] for item in tot], "retained", uncued, "same", held["same"],
          "mixed", round(held["mean_J"], 4), "positive", held["positive"])
    print("strict", [sum(r.evaluate(t[end, cut], pairs)["strict"] for t in tables) for cut in r.CUTS],
          "complete", [sum(r.evaluate(t[end, cut], pairs)["complete"] for t in tables) for cut in r.CUTS])


def costs(runs):
    print("cpu", sum(row["costs"]["cpu_s"] for row in runs),
          "rss", max(row["costs"]["peak_rss_kib"] for row in runs),
          "replay", sum(f["cpu_s"] for row in runs for f in row["replay"]),
          "rss", max(f["peak_rss_kib"] for row in runs for f in row["replay"]))


def describe(data):
    for steps in (r.STEPS, LONG):
        for order in ORDERS:
            print(steps[-1], order, end=" ")
            report([row for row in data["runs"] if row["command"][-2:] == [order, str(steps[-1])]], steps)
    costs(data["runs"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--original", type=Path, default=Path(__file__).resolve().parents[1] / "dialog-roles/trial.json.gz")
    args = ap.parse_args()
    base = r.read(args.original)
    if args.train:
        if not args.binary or args.archive.exists():
            ap.error("specify --binary and a fresh destination")
        result = train(args.train, args.binary, args.jobs)
        validate(result, base)
        r.write(args.archive, result)
    result = r.read(args.archive)
    validate(result, base)
    describe(result)
