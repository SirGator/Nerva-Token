"""Factorial development set. The cell step, recurrent memory and update gate vary."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import statistics

import dialog_roles as r
import dialog_role_order as order

CONFIGS = list(r.product((2, 3, 4, 6), (0.3, 0.65, 0.9), ("off", "positive", "negative")))


def options(config):
    ticks, memory, gate = config
    flags = ["--ticks", str(ticks), "--initial-memory", str(memory)]
    if gate != "off":
        flags.extend(["--cell-gate", "-1", "4" if gate == "positive" else "-4", "-0.5"])
    return ("trace" if gate == "off" else "full"), flags


def one(root, binary, config, seed):
    dest = root / "-".join(map(str, config))
    dest.mkdir(parents=True, exist_ok=True)
    mode, flags = options(config)
    return r.execute(dest, binary, seed, "balanced", mode, order.LONG, ("square", "2040", "original", *flags))


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, config, seed) for config in CONFIGS for seed in r.SEEDS]
        return dict(version=1, runs=[f.result() for f in futures])


def freeze(data, references, configs=CONFIGS, seeds=r.SEEDS, recipe=options):
    """Archive every strict decision, not just averages or winners of a search."""
    original = {x["seed"]: x for x in references["runs"] if x["command"][-1] == "original"}
    records = []
    for (config, seed), run in zip(r.product(configs, seeds), data["runs"], strict=True):
        mode, flags = recipe(config)
        assert run["command"] == ["roles", str(seed), "balanced", mode, "square", "2040", "original", *flags]
        tables = r.controls(run, order.LONG)
        if config == (3, 0.65, "positive"):
            assert original[seed]["scores"] == run["scores"]
            assert order.prefix(original[seed], 2040) == order.prefix(run, 2040)
        record = {k:v for k,v in run.items() if k != "scores"}
        record["settings"] = config
        final = tables[2040, "intact"]
        record["identical"] = sum(final[q+"1"] == final[q+"2"] for q in r.orientations(r.HELD+r.BALANCED))
        record["decisions"] = "".join(r.winner(z) for z in run["scores"])
        record["held_gaps"] = [r.signed_gaps(tables[2040,"intact"], pair) for pair in r.HELD]
        records.append(record)
    return dict(version=1, runs=records)


def check(record, config, seed, recipe=options):
    mode, flags = recipe(config)
    assert record["command"] == ["roles", str(seed), "balanced", mode, "square", "2040", "original", *flags]
    assert tuple(record["settings"]) == config and record["seed"] == seed and record["mode"] == mode
    n, k = (32,12)
    if "--core" in flags:
        start = flags.index("--core")+1
        n,k = map(int, flags[start:start+2])
    expected_edges = 16*k + n*((k+1)//2) + 8*((k+7)//8)
    for step, row in zip(range(30, 2041, 30), record["curve"], strict=True):
        assert row["update"] == step and row["targets"] == step*12
        assert row["transitions"] == 24*step + 12*max(0, step-120)
        assert row["cells"] == n+16 and row["edges"] == expected_edges
        assert row["phase"] == ("Development" if step<=120 else "Consolidation" if step<=240 else "FineTuning")
    assert 0 <= record["identical"] <= 30
    if config[0] == 2:
        assert record["identical"] == 30
    answers = dict(zip(r.slots(order.LONG), record["decisions"], strict=True))
    assert set(answers.values()) <= set(r.SYMBOLS + "-")
    for step, rep in zip(order.LONG[1:], record["replay"], strict=True):
        for q, y in zip(r.queries(), rep["generated"], strict=True):
            assert answers[step,"intact",q] in (y, "-")
    for q in r.queries():
        if len(q)==3:
            assert answers[2040,"cleared",q] == answers[2040,"cleared","AA"+q[2]]
    for pair, gaps in zip(r.HELD, record["held_gaps"], strict=True):
        for (q, c), gap in zip(r.product((pair,pair[::-1]),"12"), gaps, strict=True):
            if answers[2040,"intact",q+c] == q[int(c)-1]:
                assert gap > 0
    return answers


def grade(answers, cut="intact", pairs=r.HELD):
    hits = [sum(answers[2040,cut,q+str(i+1)] == q[i] for i in (0,1))
            for q in r.orientations(pairs)]
    return sum(hits), sum(a+b == 4 for a,b in zip(hits[::2], hits[1::2], strict=True))


def count_first(answers, step):
    return sum(answers[step,"intact",q] == q[0] for q in r.orientations(r.HELD))


def rows(data, configs=CONFIGS, seeds=r.SEEDS, recipe=options):
    assert len(data["runs"]) == len(configs)*len(seeds)
    for i, config in enumerate(configs):
        runs = data["runs"][i*len(seeds):(i+1)*len(seeds)]
        t = [check(run,config,seed,recipe) for run, seed in zip(runs, seeds, strict=True)]
        correct, full = zip(*(grade(a) for a in t))
        yield dict(config=config, known=sum(grade(a,pairs=r.BALANCED)[0] for a in t),
                   strict=sum(correct), complete=sum(full), byseed=full,
                   first=sum(count_first(a,120) for a in t),
                   retained=sum(count_first(a,2040) for a in t),
                   J=statistics.mean(sum(gap) for run in runs for gap in run["held_gaps"]),
                   cuts=[sum(grade(a,cut)[0] for a in t) for cut in r.CUTS],
                   cpu=sum(run["costs"]["cpu_s"] for run in runs))


def rank(row):
    return (row["complete"], row["strict"], row["retained"], -row["config"][0])


def describe(data, configs=CONFIGS, recipe=options, header="ticks memory gate"):
    results = list(rows(data, configs, recipe=recipe))
    print(header,"known strict 4/4 first retained J cpu_s 4/4-per-seed")
    for row in results:
        print(*row["config"], row["known"], row["strict"], row["complete"], row["first"], row["retained"],
              round(row["J"],2), round(row["cpu"],2), *row["byseed"])
    best = max(results,key=rank)
    print("selected",best)
    order.costs(data["runs"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--original", type=Path, default=Path(__file__).resolve().parents[1] / "dialog-roles/regions.json.gz")
    args = ap.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            ap.error("specify --binary and a fresh destination")
        result = freeze(train(args.train, args.binary, args.jobs), r.read(args.original))
        list(rows(result))
        r.write(args.archive, result)
    describe(r.read(args.archive))
