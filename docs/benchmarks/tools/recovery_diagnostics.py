"""Collect an independent suite of CPU-only controls from frozen snapshots."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from assistant_run import digest
import dialog_roles
from recovery.behavior import behavior, final_check, reconstruction
from recovery.tasks import WORLDS


def one(root,binary,split,kind,seed,m,branches):
    folder = root / f"{seed}-{m}"
    dest = folder / f"{kind}-{split}.json.gz"
    if not dest.exists():
        if kind == "final":
            record = final_check(folder,binary,split,branches)
        elif kind == "retrieval":
            record = behavior(folder,binary,split)
        elif kind == "reconstruction":
            record = reconstruction(folder,binary,split)
        elif kind == "robustness":
            from recovery.doses import robustness
            record = robustness(folder,binary,split)
        elif kind == "signals":
            from recovery.signals import physiology
            record = physiology(folder,binary,split)
        else:
            raise ValueError(f"unknown diagnostic {kind}")
        dialog_roles.write(dest,dict(engine=digest(binary),kind=kind,**record))
    x = dialog_roles.read(dest)
    if (x["engine"] != digest(binary) or x["kind"] != kind or x["world"]["mapping"] != m
            or x["world"]["seed"] != seed or x["split"] != split
            or (kind=="final" and list(x["observations"]) != branches)):
        raise ValueError("unmatched diagnostic archive")
    print("verified",kind,seed,m,flush=True)
    return x


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    parser.add_argument("--seeds",type=int,nargs="+",required=True)
    parser.add_argument("--kinds",nargs="+",default=["retrieval","reconstruction"])
    parser.add_argument("--branches",nargs="+",default=[])
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--split",choices=("valid","test"),default="valid")
    parser.add_argument("--output",default="diagnostics.json.gz")
    args = parser.parse_args()
    out = args.root / args.output
    if (out.exists() or ("final" in args.kinds and not args.branches)
            or len(set(args.seeds)) != len(args.seeds) or len(set(args.kinds)) != len(args.kinds)):
        parser.error("check output, branches, seeds and kinds")
    with ThreadPoolExecutor(args.jobs) as pool:
        futures=[pool.submit(one,args.root,args.binary,args.split,kind,seed,m,args.branches)
                 for kind,seed,m in product(args.kinds,args.seeds,WORLDS)]
        records=[f.result() for f in futures]
    dialog_roles.write(out,dict(version=1,split=args.split,seeds=args.seeds,kinds=args.kinds,
                                records=records))


if __name__=="__main__":
    main()
