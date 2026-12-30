"""Separate input and feedback timing at a fixed alphabet and token budget."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_serial_repeats as h

s, w, r, b = h.s, h.w, h.r, h.b
RECIPES = ("mixed", "balanced")
CLOCKS = {
    "held": (2, 0, 0),
    "fast": (1, 0, 0),
    "input": (1, 1, 0),
    "output": (1, 0, 1),
    "pulse": (1, 1, 1),
}
ARMS = {f"{kind}-{clock}": (kind, clock) for kind, clock in product(RECIPES, CLOCKS)}
SOURCES = {"mixed": h.BASE, "balanced": h.BASE.with_name("serial-repeats.json.gz")}


def settings(seed, clock):
    ticks, x, y = CLOCKS[clock]
    args = s.settings(seed)
    args[5] = str(ticks)
    if x:
        # All prompts in the training data have at most three internal gaps.
        args += ["--input-pauses", "even", "4", "1", "--response-wait", "1"]
    if y:
        args += ["--output-wait", "1"]
    return args


def program(seed, arm):
    kind, clock = ARMS[arm]
    parts = h.partitions(seed)
    if kind == "mixed":
        plan = s.batches(seed, kind, s.panel(seed))
    else:
        plan = h.batches(seed, kind, parts)
    if max(len(q.prompt) for block in plan for q in block) > 5:
        raise ValueError("the training schedule would not separate every prompt token")
    return parts, plan, settings(seed, clock), CLOCKS[clock][1]


def one(root, binary, arm, seed):
    parts, plan, args, wait = program(seed, arm)
    return b.run_graph(
        root, binary, arm, seed, h.pool(parts), plan, args, s.EPOCHS, input_wait=wait
    )


def train(root, binary, jobs, *, seeds=s.SEEDS, arms=ARMS):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as worker:
        tasks = [worker.submit(one, root, binary, a, v) for v, a in product(seeds, arms)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [t.result() for t in tasks],
        }


def ticks(clock):
    # The final target is predicted, not driven through the neural graph.
    period, x, y = CLOCKS[clock]
    return period * 216000 + x * 126000 + y * 90000


def compare(run, base):
    if any(run[k] != base[k] for k in ("seed", "train", "plan")):
        raise ValueError("new schedule changed the training examples")
    if run["arm"].endswith("-held"):

        def key(rec):
            return [obs["sha256"] for obs in rec["observations"]]

        if run["final"] != base["final"] or key(run) != key(base):
            raise ValueError("fixed-duration baseline did not reproduce")


def review(data, run, arm, seed):
    parts, plan, args, wait = program(seed, arm)
    p = h.pool(parts)
    b.check_run(data, run, arm, seed, plan, args, s.EPOCHS, p, input_wait=wait)
    stages = []
    for obs in run["observations"]:
        answers = w.decode(obs, b.questions(p))
        stages.append({k: s.score(groups, answers) for k, groups in parts.items()})
    return stages


def verify(data):
    if data["version"] != 1:
        raise ValueError("unknown version")
    prior = {
        (mode, d["seed"]): d
        for mode, path in SOURCES.items()
        for d in r.read(path)["runs"]
        if d["arm"] == mode
    }
    out = {a: [] for a in ARMS}
    for (v, a), run in zip(product(s.SEEDS, ARMS), data["runs"], strict=True):
        compare(run, prior[ARMS[a][0], v])
        out[a].append(review(data, run, a, v))
    return out


def report(data):
    results = verify(data)
    for a, (kind, clock) in ARMS.items():
        runs = results[a]
        agg = {k: b.aggregate(runs, k) for k in runs[0][-1]}
        v = agg["novel"]
        per = [run[-1]["novel"]["complete"] for run in runs]
        print(
            a,
            ticks(clock),
            "known 1/2/3 front/outer/back same longer",
            *(
                agg[k]["exact"]
                for k in ("single", "pair", "triple", *h.KINDS[:3], "same", "longer")
            ),
        )
        print(
            a,
            v["exact"],
            *(v["position", i] for i in range(3)),
            v["second_from_last"],
            v["complete"],
            per,
            "ready",
            v["complete"] >= 42
            and sum(n >= 7 for n in per) >= 4
            and agg["triple"]["exact"] >= 342
            and v["second_from_last"] <= 35,
        )
    for kind in RECIPES:
        baseline = results[kind + "-held"]
        candidate = results[kind + "-pulse"]
        delta = [
            y[-1]["novel"]["complete"] - x[-1]["novel"]["complete"]
            for x, y in zip(baseline, candidate, strict=True)
        ]
        repeat = sum(
            b.aggregate(candidate, k)["exact"] - b.aggregate(baseline, k)["exact"]
            for k in h.KINDS[:3]
        )
        print(
            "pulse minus held",
            kind,
            delta,
            sum(delta),
            repeat,
            sum(delta) >= 6
            and sum(d > 0 for d in delta) >= 4
            and (kind == "mixed" or repeat >= 54),
        )
    w.costs(data["runs"])


def pulse_graphs(data):
    for run in data["runs"]:
        if ARMS[run["arm"]][1] == "pulse":
            yield run, b.questions(h.pool(h.partitions(run["seed"])))


def on_device(data, root, binary):
    out = []
    for run, questions in pulse_graphs(data):
        model = root / run["arm"] / str(run["seed"]) / "model.nvt"
        if w.engines.digest(model) != run["final"]:
            raise ValueError("training export changed")
        out.append(
            w.predict(binary, model, questions, input_wait=1, wait=1, output_wait=1, device=0)
        )
    return {"engine": w.engines.digest(binary), "results": out}


def replay(data, device):
    count = equal = 0
    for (run, questions), other in zip(pulse_graphs(data), device["results"], strict=True):
        prior = run["observations"][-1]
        if (
            other["engine_sha256"] != device["engine"]
            or other["options"] != ["--device", "0", *prior["options"]]
            or (other["sha256"], other["bytes"]) != (run["final"], prior["bytes"])
            or min(other[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
        ):
            raise ValueError("changed device test")
        a, c = (w.decode(trial, questions) for trial in (prior, other))
        count += len(questions)
        equal += sum(a[q.prompt] == c[q.prompt] for q in questions)
    print(
        "CUDA exact replies",
        equal,
        count,
        sum(x["elapsed_s"] for x in device["results"]),
        sum(x["cpu_s"] for x in device["results"]),
        max(x["peak_rss_kib"] for x in device["results"]),
    )
    return equal, count


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--device-check", type=Path)
    cli.add_argument("--graphs", type=Path)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs))
    data = r.read(args.archive)
    report(data)
    if args.device_check:
        if args.graphs:
            if not args.binary or args.device_check.exists():
                cli.error("specify --binary and a fresh destination for --device-check")
            r.write(args.device_check, on_device(data, args.graphs, args.binary))
        replay(data, r.read(args.device_check))
