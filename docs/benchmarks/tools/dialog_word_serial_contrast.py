"""Vary only which two responses compete at the ambiguous middle letter."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_word_serial_onset as v

s, w, b, h, r = v.s, v.w, v.b, v.h, v.r
ARMS = {"plain": None, "outer": (0, 1, 2, 3), "back": (0, 2, 1, 3)}
WEIGHT = 4


def quartets(p):
    cases = {q.answer[:-1]: q for q in b.questions(h.pool(p))}
    tri = [q for q in chain.from_iterable(p["triple"])]
    groups = []
    for group in p["outer"]:
        a, x, _ = group[0].answer[:3]
        rows = [q for q in tri if q.answer.startswith(a + x)]
        if len(rows) != 2:
            raise ValueError("two different completions required")
        for q in rows:
            groups.append((cases[a + a + x], group[0], cases[a + x + x], q))
    # Each mixed quartet is presented 40 times. The other 200 exposures
    # per distinct triple can share prefixes without an extra gradient.
    rest = []
    for prefix in sorted({q.answer[:2] for q in tri}):
        rows = tuple(q for q in tri if q.answer.startswith(prefix))
        rest.extend([rows * 2] * 5)
    return groups + rest


def program(seed, parts):
    def short(key, n):
        groups = [(q,) * 4 for q in chain.from_iterable(parts[key])]
        return b.batches_for(groups, seed, key, n)

    groups = quartets(parts)
    # 60 mixed groups x40 = 2400. 150 same-prefix groups x20 = 3000.
    triple = b.batches_for(groups + groups[:60], seed, "compared", 900)
    mixed = s.schedule(seed, "mixed", short("single", 150), short("pair", 450), triple)
    old = h.batches(seed, "balanced", parts)
    if Counter(chain.from_iterable(mixed)) != Counter(chain.from_iterable(old)):
        raise ValueError("changed example count")
    return mixed * v.PASSES


def settings(seed, arm):
    args, wait = v.settings(seed, "strong-both")
    if order := ARMS[arm]:
        args += [
            "--contrast-prefix",
            "2",
            str(WEIGHT),
            "1",
            "--contrast-order",
            ",".join(map(str, order)),
        ]
    return args, wait


def pairs(batch, arm):
    order = ARMS[arm]
    if order:
        for i in range(0, len(batch), 4):
            for l, r in zip(order[::2], order[1::2], strict=True):
                x, y = batch[i + l].answer, batch[i + r].answer
                if x[:2] == y[:2]:
                    continue
                a, c = x[0], x[2]
                if (
                    x != a + a + c + "."
                    or y != a + c + (a if arm == "outer" else c) + "."
                    or a == c
                ):
                    raise ValueError("unmatched contrast")
                yield a, c


def check_mass(run, batches, arm):
    count, previous, targets = Counter(), 0, 0
    for row in run["curve"]:
        end = int(row["update"])
        span = batches[previous:end]
        n = sum(len(q.answer) for q in chain.from_iterable(span))
        targets += n
        if not span or int(row["targets"]) != targets:
            raise ValueError("different supervision budget")
        examples = [k for batch in span for k in pairs(batch, arm)]
        count.update(examples)
        if ARMS[arm]:
            if (
                "train_objective" not in row
                or int(row["interval_mass"]) != n + len(examples) * WEIGHT
            ):
                raise ValueError("incorrect mass")
        elif "train_nll" not in row or "interval_mass" in row:
            raise ValueError("unexpected supervision")
        previous = end
    required = Counter({(a, x): 320 for a in s.ALPHABET for x in s.ALPHABET if a != x})
    if previous != len(batches) or count != (required if ARMS[arm] else Counter()):
        raise ValueError("incomplete or uneven training")


def one(root, engine, arm, seed, setup=settings, objective=None):
    parts = h.partitions(seed)
    plan = program(seed, parts)
    args, wait = setup(seed, arm)
    run = b.run_graph(root, engine, arm, seed, h.pool(parts), plan, args, v.EPOCHS, input_wait=wait)
    check_mass(run, plan, objective or arm)
    return run


def train(root, engine, jobs, *, arms=ARMS, setup=settings, objective=None):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as worker:
        tasks = [
            worker.submit(one, root, engine, c, seed, setup, objective)
            for seed, c in product(s.SEEDS, arms)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(engine),
            "runs": [f.result() for f in tasks],
        }


def verify(data, *, arms=ARMS, setup=settings, objective=None):
    if data["version"] != 1:
        raise ValueError("unrecognized matched contrast archive")
    rows = {k: [] for k in arms}
    it = iter(data["runs"])
    for seed in s.SEEDS:
        p = h.partitions(seed)
        batches = program(seed, p)
        groups = h.pool(p)
        for arm in arms:
            run = next(it)
            args, wait = setup(seed, arm)
            b.check_run(data, run, arm, seed, batches, args, v.EPOCHS, groups, input_wait=wait)
            check_mass(run, batches, objective or arm)
            for obs in run["observations"]:
                y = w.decode(obs, b.questions(groups))
                stats = v.x.row({k: s.score(g, y) for k, g in p.items()})
                rows[arm].append(stats)
    if next(it, None) is not None:
        raise ValueError("additional graph")
    return {k: [values[i :: v.EPOCHS] for i in range(v.EPOCHS)] for k, values in rows.items()}


def effect(treatment, reference):
    gain = [a["outer"] - c["outer"] for a, c in zip(treatment, reference, strict=True)]
    diff = {
        k: sum(a[k] for a in treatment) - sum(c[k] for c in reference)
        for k in ("front", "back", "full")
    }
    return (
        gain,
        diff,
        sum(gain) >= 36
        and sum(x > 0 for x in gain) >= 4
        and min(diff["front"], diff["back"]) >= -9
        and diff["full"] >= -3,
    )


def describe(results):
    for name, stages in results.items():
        by = [sum(epoch, Counter()) for epoch in stages]
        c = by[-1]
        print(name, "ABA", *(u["outer"] for u in by))
        print(
            name,
            *(
                c[k]
                for k in (
                    "single",
                    "pair",
                    "triple",
                    "front",
                    "outer",
                    "back",
                    "same",
                    "novel",
                    "full",
                    "longer",
                )
            ),
            v.a.candidate(c),
        )


def report(data):
    results = verify(data)
    describe(results)
    for control in ("plain", "back"):
        print("outer minus", control, *effect(results["outer"][-1], results[control][-1]))
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs))
    report(r.read(args.archive))
