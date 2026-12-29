"""Run independent, preassigned three-seed blocks. No data-dependent stopping."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

import dialog_roles
from recovery.confirmation import BRANCHES, PLAN, SEEDS
from recovery.experiment import VERSION, run_graph
from recovery.records import read
from recovery.tasks import WORLDS


def block(root, binary, seeds, jobs):
    output = root / f"study-{seeds[0]}.json.gz"
    if not output.exists():
        with ThreadPoolExecutor(jobs) as pool:
            futures = [pool.submit(run_graph,root,binary,PLAN,seed,m,BRANCHES,True)
                       for seed,m in product(seeds,WORLDS)]
            runs = [f.result() for f in futures]
        dialog_roles.write(output,dict(version=VERSION,plan=asdict(PLAN),seeds=seeds,
                                       arms=BRANCHES,test=True,runs=runs))
    plan,table = read([output])
    if (plan != PLAN or tuple(table) != seeds
            or any(tuple(row) != BRANCHES for row in table.values())
            or any("A/test" not in row["A"]["12"]["observations"] for row in table.values())):
        raise ValueError(f"mismatched block {output}")
    print("verified",output,flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--blocks",type=int,choices=range(1,9),nargs="+",default=range(1,9))
    parser.add_argument("--describe",action="store_true",help="print assignments without running")
    args = parser.parse_args()
    if args.jobs < 1 or len(args.blocks)!=len(set(args.blocks)):
        parser.error("check jobs and block IDs")
    for number in args.blocks:
        seeds = SEEDS[(number-1)*3:number*3]
        print(number,PLAN,seeds,len(BRANCHES),flush=True)
        if not args.describe:
            block(args.root,args.binary,seeds,args.jobs)


if __name__=="__main__":
    main()
