"""Replay the same frozen networks at seen and unseen pause lengths and remove state."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import math
from pathlib import Path
import subprocess
import tempfile
import time

import dialog_role_pauses as timing
import dialog_role_check as check
import dialog_roles as r

TIMES = (0, 1, 2, 4, 6, 8, 12, 16, 20, 22, 24, 30, 36, 48, 64, 128)
CONDITIONS = [(d, "intact") for d in TIMES] + list(product((0, 6, 12, 24), ("traces", "cells", "empty")))
QUESTIONS = [q for q in r.queries() if len(q)==3 and q[0]!=q[1]]


def measure(binary, path, requests, vocab, ticks):
    with tempfile.TemporaryFile("w+t") as src, tempfile.TemporaryFile("w+t") as out:
        for a, delay, cut, b in requests:
            print(a.encode().hex(), delay, cut, b.encode().hex(), file=src, sep="\t")
        src.seek(0)
        start = time.monotonic()
        with subprocess.Popen([binary, "timeline", path], stdin=src, stdout=out) as proc:
            stats = r.engines.finish(proc, start)
        out.seek(0)
        responses = []
        for (a, delay, _, b), line in zip(requests, out, strict=True):
            count, *rest = line.rstrip("\n").split("\t")
            z = list(map(float, rest))
            if int(count) != ticks * (len(a)+len(b)) + delay or len(z)!=vocab or not all(map(math.isfinite, z)):
                raise ValueError("invalid timeline")
            responses.append(z)
    return stats, responses


def one(root, binary, name, seed):
    mode, _ = timing.options(name)
    path = root/name/f"balanced-{check.permutation(seed)}-{mode}-{seed}"/"step-2040.nvt"
    queries = [(q[:2], d, cut, q[2]) for d, cut in CONDITIONS for q in QUESTIONS]
    stats, z = measure(binary, path, queries, 8, 4)
    return dict(name=name, seed=seed, model=r.engines.digest(path), stats=stats, winners="".join(map(r.winner, z)))


def replay(root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, name, seed) for name, seed in product(timing.SCHEDULES, timing.SEEDS)]
        return dict(version=1, engine=r.engines.digest(binary), runs=[f.result() for f in futures])


def score(winners, pairs):
    rows = [[winners[q+str(j+1)] == q[j] for q in (p, p[::-1]) for j in (0,1)] for p in pairs]
    return sum(map(sum,rows)), sum(map(all,rows))


def tables(data, study):
    timing.verify(study)
    for (name, seed), trial, original in zip(product(timing.SCHEDULES, timing.SEEDS), data["runs"], study["runs"], strict=True):
        assert (name,seed)==(trial["name"],trial["seed"])
        assert trial["model"]==original["replay"][-1]["sha256"]
        old=r.index(original,timing.order.LONG)
        rows={}
        it=iter(trial["winners"])
        for d, cut in CONDITIONS:
            winners={q:next(it) for q in QUESTIONS}
            assert all(x in r.SYMBOLS+"-" for x in winners.values())
            rows[d,cut]=winners
            if (cut=="intact" and d in (0,6,24)) or d==0:
                ref = ("wait"+str(d) if d else dict(intact="intact",traces="traces_cleared",
                                                       cells="cells_cleared",empty="cleared")[cut])
                assert all(x==r.winner(old[2040,ref][q]) for q,x in winners.items())
            if cut=="empty":
                assert all(x==winners["AB"+q[2]] for q,x in winners.items())
            if name=="cells" and cut in ("traces","cells"):
                if cut=="traces":
                    assert winners==rows[d,"intact"]
                else:
                    assert all(x==winners["AB"+q[2]] for q,x in winners.items())
        assert next(it,None) is None
        yield name,seed,rows


def describe(data,study):
    groups = {}
    for name, seed, rows in tables(data,study):
        for c, winners in rows.items():
            results = groups.setdefault((name,c),[])
            results.append([*score(winners,check.rename(r.HELD,seed)),*score(winners,check.rename(r.BALANCED,seed))])
    for name in timing.SCHEDULES:
        print(name)
        for c in CONDITIONS:
            print(*c,*map(sum,zip(*groups[name,c],strict=True)))
    print("seconds, KiB",sum(row["stats"]["cpu_s"] for row in data["runs"]),
          max(row["stats"]["peak_rss_kib"] for row in data["runs"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline",type=Path)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--root",type=Path)
    cli.add_argument("--binary",type=Path)
    cli.add_argument("--jobs",type=int,default=5)
    args=cli.parse_args()
    base=r.read(args.baseline)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d=replay(args.root,args.binary,args.jobs)
        describe(d,base)
        r.write(args.archive,d)
    else:
        describe(r.read(args.archive),base)
