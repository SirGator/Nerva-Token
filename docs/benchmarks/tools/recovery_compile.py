"""Audit one three-start block at a time and compile a reproducible summary without retraining."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path

from assistant_run import digest
import dialog_roles
from recovery.assessment import read_diagnostics
from recovery.compile import summarize
from recovery.confirmation import PLAN, SEEDS
from recovery.records import read
from recovery_probe_check import records
from recovery_review import review

FIRST = SEEDS[::3]
VERSION = 1


def sources(folder, start):
    return [folder / f"{tag}-{start}.json.gz" for tag in ("study", "probes", "checks")]


def compile_block(folder, start, *, deep=False):
    if start not in FIRST:
        raise ValueError("unassigned block")
    files = sources(folder, start)
    plan, rows = read(files[:1], deep=deep)
    diagnostics = read_diagnostics(files[1:])
    seeds = tuple(range(start, start+3))
    if plan != PLAN or tuple(rows) != seeds or tuple(diagnostics) != seeds:
        raise ValueError("unexpected study or order")
    results = []
    for seed in seeds:
        row, instruments = rows[seed], diagnostics[seed]
        summary = summarize(row, instruments)
        results.append(dict(seed=seed, **summary, probes=list(records(instruments)),
                            interventions=list(review(instruments))))
        print("verified", seed, flush=True)
    return dict(version=VERSION, plan=asdict(plan), inputs={p.name:digest(p) for p in files},
                train=rows[start]["A"]["12"]["engine"],
                diagnostic=diagnostics[start]["signals"]["12"]["engine"], results=results)


def joined(folder, *, raw=None, starts=FIRST):
    """Combine requested whole blocks. Missing blocks never become silent exclusions."""
    if not starts or len(set(starts)) != len(starts) or not set(starts) <= set(FIRST):
        raise ValueError("missing, duplicate or unassigned blocks")
    outputs = {}
    methods = set()
    for start in sorted(starts):
        bundle = dialog_roles.read(folder / f"summary-{start}.json.gz")
        if (bundle["version"] != VERSION or bundle["plan"] != asdict(PLAN)
                or [x["seed"] for x in bundle["results"]] != list(range(start, start+3))):
            raise ValueError("invalid study summary")
        if raw is not None and bundle["inputs"] != {p.name:digest(p) for p in sources(raw, start)}:
            raise ValueError("raw file checksum mismatch")
        methods.add((bundle["train"], bundle["diagnostic"]))
        outputs.update((x["seed"], x) for x in bundle["results"])
    if len(methods) != 1:
        raise ValueError("inconsistent engines")
    return outputs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--starts", type=int, choices=FIRST, nargs="+", default=FIRST)
    parser.add_argument("--deep", action="store_true", help="regenerate and hash all training batches")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if len(set(args.starts)) != len(args.starts):
        parser.error("duplicate blocks")
    for start in args.starts:
        summary = compile_block(args.folder, start, deep=args.deep)
        path = args.output / f"summary-{start}.json.gz"
        if path.exists():
            if dialog_roles.read(path) != summary:
                raise ValueError(f"summary differs: {path}")
            print("reproduced", path)
        else:
            dialog_roles.write(path, summary)
            print("wrote", path)
    print("verified starts", len(joined(args.output, raw=args.folder, starts=args.starts)))


if __name__ == "__main__":
    main()
