"""Change only one third of the triple batches and preserve all single-slot counts."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_word_serial as s

b, w, r = s.b, s.w, s.r
KINDS = ("front", "outer", "back", "balanced")
BASE = Path(__file__).resolve().parents[1] / "dialog-words" / "serial.json.gz"


def partitions(seed):
    g = s.panel(seed)
    return {
        "single": g["train"][:6],
        "pair": g["train"][6:21],
        "triple": g["train"][21:],
        "front": g["repeat"][::3],
        "outer": g["repeat"][1::3],
        # The original probe lists CAA after AAC and ACA. Match ABB to
        # AAB and ABA so that the underlying ordered pair never changes.
        "back": sorted(g["repeat"][2::3], key=lambda row: row[0].prompt),
        "novel": g["novel"],
        "same": g["same"],
        "longer": g["longer"],
    }


def pool(g):
    return {
        "train": list(chain.from_iterable(g[k] for k in ("single", "pair", "triple", *KINDS[:3]))),
        **{k: g[k] for k in ("novel", "same", "longer")},
    }


def batches(seed, arm, p):
    short = b.batches_for(p["single"], seed, "single", 150)
    pairs = b.batches_for(p["pair"], seed, "pairs", 450)
    triples = b.batches_for(p["triple"], seed, "triples", 600)
    if arm not in KINDS:
        raise ValueError("unknown duplication pattern")
    # Keep the identities of the two letters and their order constant
    # across single-pattern schedules. Each has 240 complete passes.
    slots = [arm] if arm != "balanced" else KINDS[:3]
    rows = list(chain.from_iterable(p[k] for k in slots))
    extended = b.batches_for(rows, seed, "double", 300)
    return s.schedule(seed, "mixed", short, pairs, triples + extended)


def one(root, binary, arm, seed):
    g = partitions(seed)
    return b.run_graph(
        root, binary, arm, seed, pool(g), batches(seed, arm, g), s.settings(seed), s.EPOCHS
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as worker:
        tasks = [worker.submit(one, root, binary, a, v) for v, a in product(s.SEEDS, KINDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [t.result() for t in tasks],
        }


def verify(data):
    if data["version"] != 1:
        raise ValueError("unknown version")
    results = {k: [] for k in KINDS}
    for (v, a), run in zip(product(s.SEEDS, KINDS), data["runs"], strict=True):
        g = partitions(v)
        q = pool(g)
        b.check_run(data, run, a, v, batches(v, a, g), s.settings(v), s.EPOCHS, q)
        stages = []
        for obs in run["observations"]:
            outputs = w.decode(obs, b.questions(q))
            stages.append({k: s.score(groups, outputs) for k, groups in g.items()})
        results[a].append(stages)
    return results


def show(results, reference):
    stages = reference["mixed"]
    for a, runs in results.items():
        v = [run[-1]["novel"] for run in runs]
        delta = [y["complete"] - x[-1]["novel"]["complete"] for x, y in zip(stages, v, strict=True)]
        stats = sum(v, Counter())
        print(
            a,
            "known 1/2/3 front/outer/back same longer",
            *(
                b.aggregate(runs, k)["exact"]
                for k in ("single", "pair", "triple", *KINDS[:3], "same", "longer")
            ),
        )
        print(
            a,
            "novel, positions, last, first, groups, gain",
            stats["exact"],
            *(stats["position", i] for i in range(3)),
            stats["second_from_last"],
            stats["second_from_first"],
            stats["complete"],
            delta,
        )
        print(a, "trajectory", *(b.aggregate(runs, "novel", i)["complete"] for i in range(4)))
        print(
            a,
            "ready",
            stats["complete"] >= 42
            and sum(g["complete"] >= 7 for g in v) >= 4
            and b.aggregate(runs, "triple")["exact"] >= 342
            and stats["second_from_last"] <= 35,
        )
    u = results["outer"]
    before = results["back"]
    change = [
        x[-1]["novel"]["complete"] - y[-1]["novel"]["complete"]
        for x, y in zip(u, before, strict=True)
    ]
    print(
        "outer vs back",
        change,
        sum(change),
        sum(x > 0 for x in change),
        sum(change) >= 6 and sum(x > 0 for x in change) >= 4,
    )


def report(data):
    base = r.read(BASE)
    if data["engine"] != base["engine"]:
        raise ValueError("different engine")
    show(verify(data), s.verify(base))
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
