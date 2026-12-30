"""Audit one assignment block at a time and freeze reproducible per-start statistics."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path

from assistant_run import digest
import dialog_roles
from recovery.assignment_scores import summarize
from recovery.assignment_study import FIRST, PRACTICE, Block, read_pair
from recovery_assignment_probes import read_probes


def inputs(folder, block):
    return {name:digest(block.file(folder, name)) for name in ("assign", "longer", "frozen")}


def compile_block(folder, block, *, deep=False):
    short, longer = read_pair(folder, block, deep=deep)
    probes, engine = read_probes(folder, block, short, longer)
    results = []
    for seed in block.seeds:
        stats = summarize(block, short[seed], longer[seed], probes[seed])
        results.append(dict(seed=seed, **stats))
        print("verified assignment outcomes", seed, flush=True)
    return dict(version=1, inputs=inputs(folder, block), plan=asdict(block.plan),
                training=short[block.start]["A"]["12"]["engine"], diagnostic=engine, results=results)


def joined(folder, *, raw=None, starts=FIRST):
    """Short engineering cases can only be loaded separately, never pooled."""
    if (not starts or len(starts) != len(set(starts))
            or not (set(starts) <= set(FIRST) or tuple(starts) == (PRACTICE,))):
        raise ValueError("unassigned blocks or mixture of cohorts")
    rows, methods = {}, set()
    for start in sorted(starts):
        block = Block(start)
        bundle = dialog_roles.read(block.file(folder, "summary"))
        seeds = tuple(r["seed"] for r in bundle["results"])
        if (bundle["version"] != 1 or bundle["plan"] != asdict(block.plan) or seeds != block.seeds
                or (raw and bundle["inputs"] != inputs(raw, block))):
            raise ValueError("mismatched assignment summary")
        methods.add((bundle["training"], bundle["diagnostic"]))
        rows.update((r["seed"], r) for r in bundle["results"])
    if len(methods) != 1:
        raise ValueError("different assignment binaries")
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--starts", type=int, choices=FIRST, nargs="+")
    group.add_argument("--practice", action="store_true")
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    starts = (PRACTICE,) if args.practice else args.starts or FIRST
    if len(starts) != len(set(starts)):
        parser.error("duplicate assignment blocks")
    args.output.mkdir(parents=True, exist_ok=True)
    for start in starts:
        block = Block(start)
        path = block.file(args.output, "summary")
        values = compile_block(args.folder, block, deep=args.deep)
        if path.exists():
            if dialog_roles.read(path) != values:
                raise ValueError(f"summary differs: {path}")
            print("reproduced", path)
        else:
            dialog_roles.write(path, values)
            print("wrote", path)
    print("verified starts", len(joined(args.output, raw=args.folder, starts=starts)))


if __name__ == "__main__":
    main()
