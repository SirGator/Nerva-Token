"""Small development studies with the same held pairs and new independent exports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import dialog_role_timing as timing

import dialog_roles as r
import dialog_role_order as order

GATE = [(4, 0.3, a, b, c) for a,b,c in product((-4,-1,2), (0,4,8), (-2,-0.5,1))]
GATE += [(4,m,-1,4,-0.5) for m in (0,0.15,0.45)]
SIZE = [(4, n, k) for n, k in product((16, 32, 64, 128), (4,8,12,16,24,32)) if k<=n]
STUDIES = {"gate": GATE, "size": SIZE}


def args_for(study, config):
    if study == "gate":
        ticks, memory, a, b, c = config
        return ["--ticks", str(ticks), "--initial-memory", str(memory), "--cell-gate", *map(str,(a,b,c))]
    if study == "size":
        ticks, width, degree = config
        return ["--ticks", str(ticks), "--initial-memory", "0.3", "--cell-gate", "-4", "8", "-0.5",
                "--core", str(width), str(degree)]
    raise ValueError(study)


def one(root, binary, study, i, seed):
    dest = root / str(i)
    dest.mkdir(parents=True, exist_ok=True)
    flags = args_for(study, STUDIES[study][i])
    return r.execute(dest, binary, seed, "balanced", "full", order.LONG,
                     ("square", "2040", "original", *flags))


def train(root, binary, jobs, study="gate"):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, study, i, seed)
                   for i in range(len(STUDIES[study])) for seed in r.SEEDS]
        return dict(version=1, study=study, runs=[f.result() for f in futures])


def settings(study):
    def recipe(config):
        return "full", args_for(study, config)
    return recipe


def compact(data):
    study = data["study"]
    archive = timing.freeze(data, {"runs":[]}, STUDIES[study], recipe=settings(study))
    archive["study"] = study
    return archive


def report(archive):
    study = archive["study"]
    timing.describe(archive, STUDIES[study], settings(study), study)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--study", choices=STUDIES, default="gate")
    args = ap.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            ap.error("specify --binary and a fresh destination")
        result = compact(train(args.train, args.binary, args.jobs, args.study))
        list(timing.rows(result, STUDIES[args.study], recipe=settings(args.study)))
        r.write(args.archive, result)
    report(r.read(args.archive))
