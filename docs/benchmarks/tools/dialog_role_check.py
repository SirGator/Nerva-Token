"""New graphs and independent training-pair permutations per start."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import dialog_roles as r
import dialog_role_order as order
import dialog_role_replication as replication

STARTS = range(16480, 16490)
CONFIGS = [*r.product((3,4), (0.65,0.3), ("full",)),
           (4,0.3,"trace"), (4,0.3,"gate"), (4,0.3,"plain")]


def permutation(seed):
    return "".join(sorted(r.LETTERS, key=lambda x: hashlib.sha256(
        f"nerva-roles-check/{seed}/{x}".encode("ascii")).digest()))


def rename(pairs, seed):
    table = str.maketrans(r.LETTERS, permutation(seed))
    return tuple(p.translate(table) for p in pairs)


def one(root, binary, config, seed):
    ticks, memory, mode = config
    dest = root / "-".join(map(str, config))
    dest.mkdir(parents=True, exist_ok=True)
    return r.execute(dest, binary, seed, "balanced-" + permutation(seed), mode, order.LONG,
                     ("square", "2040", "original", "--ticks", str(ticks), "--initial-memory", str(memory)))


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, config, seed) for config in CONFIGS for seed in STARTS]
        return dict(version=1, runs=[f.result() for f in futures])


def check(run, seed, mode, opts, late=order.LONG):
    kind = "balanced-" + permutation(seed)
    assert run["command"] == ["roles", str(seed), kind, mode, *opts]
    assert (run["kind"], run["mode"], run["seed"]) == (kind, mode, seed)
    held, known = rename(r.HELD, seed), rename(r.BALANCED, seed)
    assert set(r.orientations(held)).isdisjoint(r.orientations(known))
    assert len(set(r.orientations(held+known))) == 30
    tables = r.controls(run, late)
    end = late[-1]
    for step, row in zip(range(30, end+1, 30), run["curve"], strict=True):
        assert row["update"] == step and row["targets"] == 12*step
        assert row["transitions"] == 24*step + 12*max(0, step-120)
        assert row["phase"] == ("Development" if step<=120 else "Consolidation" if step<=240 else "FineTuning")
    answers = tables[end,"intact"]
    first = [sum(r.winner(tables[step,"intact"][q]) == q[0] for q in r.orientations(held)) for step in (120,end)]
    return dict(seed=seed, first=first[0], retained=first[1], known=r.evaluate(answers,known),
                held=r.evaluate(answers,held), cuts={c:r.evaluate(tables[end,c],held) for c in r.CUTS})


def verify(data):
    result = {}
    for ((ticks, memory, mode),seed), run in zip(r.product(CONFIGS,STARTS),data["runs"],strict=True):
        opts = ["square", "2040", "original", "--ticks", str(ticks), "--initial-memory", str(memory)]
        assert all(row["cells"] == 48 and row["edges"] == 400 for row in run["curve"])
        result.setdefault((ticks,memory,mode),[]).append(check(run,seed,mode,opts))
    return result


def summarize(rows):
    held = r.combine([x["held"] for x in rows])
    known = r.combine([x["known"] for x in rows])
    by_start = [x["held"]["complete"] for x in rows]
    print("first",sum(x["first"] for x in rows), "kept",sum(x["retained"] for x in rows),
          "train",known["strict"], "held",held["strict"],held["both"],held["complete"],
          "by seed",by_start,"meet",sum(n>=4 for n in by_start),"same",held["same"],"J",round(held["mean_J"],3))
    for k in ("strict","complete"):
        print(k,[sum(x["cuts"][cut][k] for x in rows) for cut in r.CUTS])
    return by_start


def describe(data):
    results = verify(data)
    nums = {}
    for config,rows in results.items():
        print(*config,end=" ")
        nums[config] = summarize(rows)
    print("primary",replication.compare(nums[CONFIGS[0]],nums[CONFIGS[3]]))
    order.costs(data["runs"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            ap.error("specify --binary and a fresh destination")
        result = train(args.train, args.binary, args.jobs)
        verify(result)
        r.write(args.archive, result)
    describe(r.read(args.archive))
