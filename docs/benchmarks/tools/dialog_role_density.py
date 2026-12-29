"""Independent test of afferent coverage at fixed time, and two matched edge counts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dialog_roles as r
import dialog_role_order as order
import dialog_role_check as check

SEEDS = range(16490, 16510)
ARMS = {
    "A": (32,12,400,"full"),
    "B": (16,12,304,"full"),
    "C": (32,24,792,"full"),
    "D": (16,8,200,"full"),
    "E": (42,8,304,"full"),
    "F": (16,12,304,"full"),
    "G": (16,12,304,"trace"),
    "H": (16,12,304,"gate"),
    "I": (16,12,304,"plastic"),
}


def options(arm):
    n,k,_,mode = ARMS[arm]
    opts = ["square","2040","original","--ticks","4","--initial-memory","0.3","--core",str(n),str(k)]
    if arm not in ("F", "G"):
        opts += ["--cell-gate","-4","8","-0.5"]
    return mode,opts


def one(root,binary,arm,seed):
    dest = root/arm
    dest.mkdir(parents=True,exist_ok=True)
    mode,opts = options(arm)
    return r.execute(dest,binary,seed,"balanced-"+check.permutation(seed),mode,order.LONG,opts)


def train(root,binary,jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures=[pool.submit(one,root,binary,arm,seed) for arm in ARMS for seed in SEEDS]
        return dict(version=1,runs=[f.result() for f in futures])


def verify(data):
    result = {}
    initial = {}
    for (arm,seed),run in zip(r.product(ARMS,SEEDS),data["runs"],strict=True):
        mode,opts = options(arm)
        n,k,total,_ = ARMS[arm]
        assert total == 16*k + n*((k+1)//2) + 8*((k+7)//8)
        row = check.check(run,seed,mode,opts)
        if arm in ("B","I"):
            z0 = r.index(run,order.LONG)[0,"intact"]
            assert initial.setdefault(seed,z0) == z0
        for line in run["curve"]:
            assert line["cells"] == n + 16 + line["born"]
            assert line["edges"] == total + 2*line["born"] + line["formed"] - line["pruned"]
            if mode!="plastic":
                assert line["born"] == line["formed"] == line["pruned"] == 0
        result.setdefault(arm,[]).append(row)
    return result


def compare(before,after):
    a,b = ([x["held"]["complete"] for x in rows] for rows in (before,after))
    inc = sum(y>x for x,y in zip(a,b,strict=True))
    delta = sum(b)-sum(a)
    return inc,delta,inc>=14 and delta>=24,sum(y>=4 for y in b)>=16


def describe(data):
    results = verify(data)
    for arm,rows in results.items():
        print(arm,end=" ")
        check.summarize(rows)
    print("A to B",compare(results["A"],results["B"]))
    order.costs(data["runs"])


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path)
    ap.add_argument("--train",type=Path)
    ap.add_argument("--binary",type=Path)
    ap.add_argument("--jobs",type=int,default=5)
    args = ap.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            ap.error("specify --binary and a fresh destination")
        result = train(args.train,args.binary,args.jobs)
        verify(result)
        r.write(args.archive,result)
    describe(r.read(args.archive))
