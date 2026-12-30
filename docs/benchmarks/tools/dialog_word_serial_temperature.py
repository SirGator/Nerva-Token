"""Direct output temperature during training, with identical questions and inputs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_serial_neighbors as x

t, h, w, r, b, s = x.t, x.h, x.w, x.r, x.b, x.s
STEPS = ("0.005", "0.01", "0.02", "0.04", "0.08")
ARMS = {f"{c}-{v}": (c, v) for c, v in product(x.CLOCKS, STEPS)}


def program(seed, arm):
    clock, v = ARMS[arm]
    parts, plan, opts, wait = t.program(seed, "balanced-" + clock)
    return parts, plan, [*opts, "--temperature", v], wait


def one(root, binary, arm, seed):
    parts, plan, args, wait = program(seed, arm)
    return b.run_graph(
        root, binary, arm, seed, h.pool(parts), plan, args, s.EPOCHS, input_wait=wait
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
        raise ValueError("unrecognized temperature archive")
    base = {(v["seed"], v["arm"]): v for v in r.read(x.PREVIOUS)["runs"]}
    results = {a: [] for a in ARMS}
    for (v, a), run in zip(product(s.SEEDS, ARMS), data["runs"], strict=True):
        clock, temp = ARMS[a]
        prior = base[v, "balanced-" + clock]
        if (run["train"], run["plan"]) != (prior["train"], prior["plan"]):
            raise ValueError("changed reference exposure")
        if temp == "0.02" and [o["sha256"] for o in run["observations"]] != [
            o["sha256"] for o in prior["observations"]
        ]:
            raise ValueError("changed standard temperature results")
        parts, batches, settings, wait = program(v, a)
        p = h.pool(parts)
        b.check_run(data, run, a, v, batches, settings, s.EPOCHS, p, input_wait=wait)
        obs = run["observations"][-1]
        y = w.decode(obs, b.questions(p))
        results[a].append(x.row({k: s.score(g, y) for k, g in parts.items()}))
    return results


def contrast(earlier, later):
    aba = [c["outer"] - a["outer"] for a, c in zip(earlier, later, strict=True)]
    left = sum(earlier, Counter())
    right = sum(later, Counter())
    triple = right["full"] - left["full"]
    short = sum(right[k] - left[k] for k in ("single", "pair"))
    return (
        aba,
        triple,
        short,
        sum(aba) >= 54 and sum(d > 0 for d in aba) >= 4 and triple >= -3 and short >= -10,
    )


def candidate(a):
    return (
        a["full"] >= 42
        and a["triple"] >= 342
        and a["single"] + a["pair"] >= 206
        and min(a[k] for k in h.KINDS[:3]) >= 144
    )


def report(data):
    results = verify(data)
    for name, runs in results.items():
        a = sum(runs, Counter())
        print(
            name,
            *(
                a[k]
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
            candidate(a),
        )
    print("0.04 vs 0.02", *contrast(results["input-0.02"], results["input-0.04"]))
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
