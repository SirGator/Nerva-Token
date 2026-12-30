"""Measure or verify frozen responses for the separate assignment study."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from assistant_run import digest
import dialog_roles
from recovery.assignment_probes import measure, stages, verify
from recovery.assignment_study import FIRST, PRACTICE, Block, read_pair
from recovery.tasks import WORLDS


def read_probes(folder, block, short, longer, *, binary=None, jobs=1):
    output = block.file(folder, "frozen")
    sources = {key: digest(block.file(folder, key)) for key in ("assign", "longer")}
    keys = list(product(block.seeds, WORLDS))

    def capture(key):
        seed, m = key
        w = block.plan.world(seed, m)
        data = measure(folder, binary, block, w, stages(short[seed], longer[seed], m))
        print("measured", seed, m, flush=True)
        return dict(seed=seed, mapping=m, responses=data)

    if binary and not output.exists():
        with ThreadPoolExecutor(jobs) as pool:
            rows = list(pool.map(capture, keys))
        dialog_roles.write(output, dict(version=1, sources=sources, engine=digest(binary), rows=rows))
    values = dialog_roles.read(output)
    if (values["version"] != 1 or values["sources"] != sources
            or (binary and values["engine"] != digest(binary))):
        raise ValueError("unmatched assignment probes")
    probes = {}
    for (seed, m), row in zip(keys, values["rows"], strict=True):
        if row["seed"] != seed or row["mapping"] != m:
            raise ValueError("reordered assignment probes")
        w = block.plan.world(seed, m)
        models = stages(short[seed], longer[seed], m)
        verify(row["responses"], values["engine"], block, w, models)
        probes.setdefault(seed, {})[m] = row["responses"]
    return probes, values["engine"]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--binary", type=Path, help="perform missing measurements on local exports")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--starts", type=int, choices=FIRST, nargs="+")
    group.add_argument("--practice", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    starts = (PRACTICE,) if args.practice else args.starts or FIRST
    if args.jobs < 1 or len(starts) != len(set(starts)):
        parser.error("check number of jobs and unique blocks")
    for start in starts:
        block = Block(start)
        read_probes(args.folder, block, *read_pair(args.folder, block),
                    binary=args.binary, jobs=args.jobs)
        print("verified frozen assignment controls", start, flush=True)


if __name__ == "__main__":
    main()
