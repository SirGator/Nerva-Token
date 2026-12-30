"""Group repeated letters with their minimal changes at fixed sample counts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_word_serial_clock as t

w, b, h, s, r = t.w, t.b, t.h, t.s, t.r
CLOCKS = ("input", "fast")
ORDERS = ("near", "shift", "loose")
ARMS = {f"{c}-{o}": (c, o) for c, o in product(CLOCKS, ORDERS)}
PREVIOUS = h.BASE.with_name("serial-clock.json.gz")


def triples(groups):
    return [q for block in groups if len(block[0].prompt) == 4 for q in block]


def neighbors(parts, later):
    """Repeat one letter. Replace its earlier or later occurrence in two ways."""
    seen = triples(parts["triple"])
    groups = []
    for key in h.KINDS[:3]:
        for q in triples(parts[key]):
            word = q.prompt[:3]
            earlier, last = {"front": (0, 1), "outer": (0, 2), "back": (1, 2)}[key]
            pos = last if later else earlier
            if len(set(word)) != 2 or q.prompt[earlier] != q.prompt[last]:
                raise ValueError("not a repeated pair")

            def mask(x, pos=pos):
                return x.prompt[:pos] + x.prompt[pos + 1 :]

            options = tuple(x for x in seen if mask(q) == mask(x))
            if len(options) != 2 or options[0] == options[1]:
                raise ValueError("expected two distinct matched neighbors")
            groups.append((q, *options))
    if len(groups) != 90 or Counter(x for _, *xs in groups for x in xs) != Counter(seen * 3):
        raise ValueError("unbalanced letter completions")
    return groups


def triplets(seed, parts):
    pools = [neighbors(parts, later) for later in (False, True)]
    return [g for k in range(80) for g in w.arrange(pools[k % 2], seed, f"neighbors/{k}")]


def windows(seed, rows, order):
    """Do the permutation only inside windows of 40 triplets."""
    if len(rows) % 40 or order not in ORDERS:
        raise ValueError("expected full comparison windows and a known order")
    for start in range(0, len(rows), 40):
        matched = rows[start : start + 40]
        if order == "loose":
            examples = w.arrange(list(chain.from_iterable(matched)), seed, f"loose/{start}")
        else:
            companions = matched if order == "near" else matched[-8:] + matched[:-8]
            examples = [
                item
                for (q, _, _), (_, a, c) in zip(matched, companions, strict=True)
                for item in (q, a, c)
            ]
        yield from (tuple(examples[i : i + w.BATCH]) for i in range(0, len(examples), w.BATCH))


def plan(seed, order, parts):
    prior = h.batches(seed, "balanced", parts)
    matched = triplets(seed, parts)
    new = list(windows(seed, matched, order))
    if len(new) != 900 or Counter(triples(new)) != Counter(triples(prior)):
        raise ValueError("word exposure changed")
    it = iter(new)
    return [next(it) if len(block[0].prompt) == 4 else block for block in prior]


def together(batches, parts):
    """For each double, how many one-letter neighbors occur in the same update?"""
    # In a loose schedule there is no unique pairing. Count all four
    # legitimate one-character neighbors per repeated example.
    by = defaultdict(set)
    for later in (False, True):
        for q, a, c in neighbors(parts, later):
            by[q].update((a, c))
    if set(map(len, by.values())) != {4}:
        raise ValueError("expected four one-character neighbors")
    result = Counter()
    for block in batches:
        seen = set(block)
        result.update(len(by[q] & seen) for q in block if q in by)
    return result


def one(root, binary, arm, seed):
    clock, order = ARMS[arm]
    parts = h.partitions(seed)
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        h.pool(parts),
        plan(seed, order, parts),
        t.settings(seed, clock),
        s.EPOCHS,
        input_wait=t.CLOCKS[clock][1],
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as worker:
        tasks = [worker.submit(one, root, binary, a, v) for v, a in product(s.SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in tasks],
        }


def verify(data):
    if data["version"] != 1:
        raise ValueError("unknown grouping archive")
    stored = r.read(PREVIOUS)
    results = {}
    for (v, a), run in zip(product(s.SEEDS, ARMS), data["runs"], strict=True):
        clock, order = ARMS[a]
        parts = h.partitions(v)
        groups = h.pool(parts)
        batches = plan(v, order, parts)
        b.check_run(
            data,
            run,
            a,
            v,
            batches,
            t.settings(v, clock),
            s.EPOCHS,
            groups,
            input_wait=t.CLOCKS[clock][1],
        )
        y = w.decode(run["observations"][-1], b.questions(groups))
        results[clock, order, v] = (
            {k: s.score(g, y) for k, g in parts.items()},
            together(batches, parts),
        )
    for run in stored["runs"]:
        mode, clock = t.ARMS[run["arm"]]
        if mode == "balanced" and clock in CLOCKS:
            v = run["seed"]
            final = t.review(stored, run, run["arm"], v)[-1]
            parts = h.partitions(v)
            results[clock, "original", v] = (
                final,
                together(h.batches(v, "balanced", parts), parts),
            )
    return results


def row(scores):
    names = ("single", "pair", "triple", "front", "outer", "back", "same", "novel", "longer")
    out = Counter({k: scores[k]["exact"] for k in names})
    out["full"] = scores["novel"]["complete"]
    out["repeat"] = sum(out[k] for k in h.KINDS[:3])
    return out


def contrast(near, shift):
    changes = [a["repeat"] - b["repeat"] for a, b in zip(near, shift, strict=True)]
    left = sum(near, Counter())
    right = sum(shift, Counter())
    full = left["full"] - right["full"]
    short = sum(left[k] - right[k] for k in ("single", "pair"))
    return (
        changes,
        full,
        short,
        sum(changes) >= 54 and sum(x > 0 for x in changes) >= 4 and full >= -3 and short >= -10,
    )


def report(data):
    results = verify(data)
    for clock in CLOCKS:
        by = {}
        for order in ("original", *ORDERS):
            rows = [results[clock, order, v] for v in s.SEEDS]
            by[order] = [row(d) for d, _ in rows]
            a = sum(by[order], Counter())
            count = sum((n for _, n in rows), Counter())
            if sum(count.values()) != 43200:
                raise ValueError("wrong number of repetitions")
            print(
                clock,
                order,
                *(
                    a[k]
                    for k in (
                        "single",
                        "pair",
                        "triple",
                        "front",
                        "outer",
                        "back",
                        "repeat",
                        "same",
                        "novel",
                        "full",
                        "longer",
                    )
                ),
                "neighbors",
                *(count[i] for i in range(5)),
            )
        print(clock, "near minus shift", *contrast(by["near"], by["shift"]))
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs))
    report(r.read(args.archive))
