"""Separate name matching and positional selection from local value assignment."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_steps as w

SEEDS = range(16530, 16533)
TASKS = ("match", "locate", "ordinal", "bind", "short", "contrast")
# Same initial graph, vary only clock or allow structural development.
ARMS = {
    "immediate": (2, 0, False),
    "pause": (2, 1, False),
    "longer": (2, 2, False),
    "growth": (2, 1, True),
}
EPOCHS = 4
PER_EPOCH = 540


def block(task, a, b):
    if task == "match":
        return [w.Case(a + b + "?" + q, str(t) + ".") for t, q in enumerate((a, b), 1)]
    if task not in TASKS:
        raise ValueError(f"unknown task {task}")
    sep = "" if task == "short" else "?"
    result = []
    for i, j in product("12", repeat=2):
        history = a + i + b + j + sep
        for t, (q, value) in enumerate(((a, i), (b, j)), 1):
            cue = str(t) if task == "ordinal" else q
            label = str(t) if task == "locate" else value
            result.append(w.Case(history + cue, label + "."))
    return result


def blocks(seed, task, pairs):
    return [block(task, a, b) for a, b in r.orientations(w.check.rename(pairs, seed))]


def batches_for(groups, seed, label, updates, batch=w.BATCH):
    repeats, extra = divmod(batch * updates, sum(map(len, groups)))
    assert not extra and len({len(g) for g in groups}) == 1 and batch % len(groups[0]) == 0
    seq = [
        q
        for i in range(repeats)
        for group in w.arrange(groups, seed, f"{label}/{i}")
        for q in group
    ]
    return [tuple(seq[i : i + batch]) for i in range(0, len(seq), batch)]


def batches(seed, task):
    train = blocks(seed, task, r.BALANCED)
    # Double practice on the two assignments with different values.
    if task == "contrast":
        train = [g[2:6] for g in train]
    return batches_for(train, seed, "binding", PER_EPOCH) * EPOCHS


def panels(seed, task):
    return {
        key: blocks(seed, task, pairs) for key, pairs in (("train", r.BALANCED), ("novel", r.HELD))
    }


def questions(groups):
    return list(chain.from_iterable(g for pairs in groups.values() for g in pairs))


def recipe(seed, name):
    ticks, wait, plastic = ARMS[name]
    args = w.recipe(seed, EPOCHS, core=32, degree=24, ticks=ticks, plastic=plastic)
    if wait:
        args += ["--response-wait", str(wait)]
    return args


def run_graph(
    root, binary, name, seed, groups, training, settings, epochs, alphabet=w.SYMBOLS, *, input_wait=0
):
    wait = (
        int(settings[settings.index("--response-wait") + 1]) if "--response-wait" in settings else 0
    )
    output = (
        int(settings[settings.index("--output-wait") + 1]) if "--output-wait" in settings else 0
    )
    qs = questions(groups)
    assert len({q.prompt for q in qs}) == len(qs)
    path = root / name / str(seed)
    record = w.execute(path, binary, training, epochs, settings)
    obs = []
    for epoch in range(1, epochs + 1):
        m, stats = w.freeze(binary, path, epoch)
        result = w.predict(binary, m, qs, alphabet, wait=wait, input_wait=input_wait, output_wait=output)
        obs.append(dict(**result, freeze=stats))
    assert obs[-1]["sha256"] == record["final"]
    return dict(arm=name, seed=seed, **record, observations=obs)


def one(root, binary, task, arm, seed):
    return run_graph(
        root,
        binary,
        f"{task}-{arm}",
        seed,
        panels(seed, task),
        batches(seed, task),
        recipe(seed, arm),
        EPOCHS,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(one, root, binary, t, a, s) for t, a, s in product(TASKS, ARMS, SEEDS)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def diagnostics(groups, outputs):
    scores = w.score(groups, outputs)
    for group in groups:
        if len(group) == 1:
            # Standalone questions have no counterfactual partner.
            continue
        hits = [q.answer == outputs[q.prompt] for q in group]
        scores["switch"] += sum(a and b for a, b in zip(hits[::2], hits[1::2], strict=True))
        scores["unchanged"] += sum(
            outputs[a.prompt][0] == outputs[b.prompt][0]
            for a, b in zip(group[::2], group[1::2], strict=True)
            if a.answer != b.answer
        )
        if len(group) == 8:
            scores["first_conflict"] += hits[2] + hits[4]
            scores["second_conflict"] += hits[3] + hits[5]
            scores["conflicts"] += all(hits[2:6])
            scores["above_six"] += sum(hits) > 6
    return scores


def check_run(
    data, run, name, seed, training, settings, epochs, groups, alphabet=w.SYMBOLS, *, input_wait=0
):
    assert (name, seed) == (run["arm"], run["seed"])
    assert [run["train"], run["plan"]] == list(map(w.sha, w.prepare(training, epochs)))
    assert run["settings"] == settings
    assert len(run["observations"]) == epochs and run["final"] == run["observations"][-1]["sha256"]
    last = run["curve"][-1]
    turns = int(settings[settings.index("--turns") + 1]) if "--turns" in settings else 1
    assert turns > 0 and all(len(batch) % turns == 0 for batch in training)
    links = sum(len(batch) - len(batch) // turns for batch in training)
    assert [int(last[k]) for k in ("targets", "transitions", "update")] == [
        sum(len(q.answer) for q in chain.from_iterable(training)),
        sum(len(q.prompt) + len(q.answer) - 1 for q in chain.from_iterable(training)) + links,
        len(training),
    ]
    opts = ["raw"]
    if input_wait:
        opts += ["--input-wait", str(input_wait)]
    for option in ("--response-wait", "--output-wait"):
        if option in settings:
            opts += [option, settings[settings.index(option) + 1]]
    qs = questions(groups)
    seen = {q.prompt for q in chain.from_iterable(training)}
    assert not any(
        q.prompt in seen
        for part, g in groups.items()
        if part != "train"
        for q in chain.from_iterable(g)
    )
    stats = []
    for obs in run["observations"]:
        assert obs["engine_sha256"] == data["engine"] and obs["options"] == opts
        y = w.decode(obs, qs, alphabet)
        assert len(y) == len(qs)
        stats.append({k: diagnostics(g, y) for k, g in groups.items()})
    return stats


def verify(data):
    take = {}
    plans = {}
    for (task, arm, seed), run in zip(product(TASKS, ARMS, SEEDS), data["runs"], strict=True):
        if (seed, task) not in plans:
            plans[seed, task] = batches(seed, task)
        stats = check_run(
            data,
            run,
            f"{task}-{arm}",
            seed,
            plans[seed, task],
            recipe(seed, arm),
            EPOCHS,
            panels(seed, task),
        )
        take.setdefault((task, arm), []).append(stats)
    return take


def aggregate(runs, part="novel", index=-1):
    return sum((row[index][part] for row in runs), Counter())


def describe(data):
    print("task arm train hits, new hits, complete by epoch, conflict hits 1/2, unchanged")
    for (task, arm), runs in verify(data).items():
        a = aggregate(runs, "train")
        b = aggregate(runs)
        print(
            task,
            arm,
            f"{a['exact']}/{a['n']}",
            f"{b['exact']}/{b['n']}",
            *(aggregate(runs, index=i)["complete"] for i in range(EPOCHS)),
            b["first_conflict"],
            b["second_conflict"],
            b["unchanged"],
        )
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive))
