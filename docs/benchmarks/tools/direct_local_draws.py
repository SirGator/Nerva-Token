"""Save direct word graphs and independently sample whole continuations."""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from itertools import product
from pathlib import Path

from direct_local_pairing import EXAMPLE, collect, execute, read
from direct_local_distribution import LONG, ROOT, TEST, load, select, evaluate

COUNT = 128
CONFIGS = tuple(product(TEST, (0, 3)))


def name(s, d):
    return f"animals-{s}-{d}.nvt"


def run(root, jobs, factor):
    root.mkdir(exist_ok=False)
    exe = EXAMPLE.resolve()

    def save(case):
        s, d = case
        path = Path(name(s, d))
        command = (exe, "--local-pairing", "transfer", "save", s, d, 0.5, 256, path)
        out, resource = execute(command)
        assert not out
        return dict(resource, size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    with chdir(root), ThreadPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(save, CONFIGS))
        with Path("models.tsv").open("x") as f:
            writer = csv.DictWriter(f, fieldnames=records[0], delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        collect(Path("draws"), commands(exe, factor), jobs)


def commands(exe, factor):
    return [(exe, "--local-pairing", "transfer", "sample", name(s,d), COUNT, factor, (s << 8)+d)
            for s,d in CONFIGS]


def verify(root, factor, data):
    with (root / "models.tsv").open() as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    for r, (s,d) in zip(records, CONFIGS, strict=True):
        assert r["command"] == f"--local-pairing transfer save {s} {d} 0.5 256 {name(s,d)}"
        assert int(r["size"]) > 0 and len(bytes.fromhex(r["sha256"])) == 32
        path = root / name(s,d)
        if path.exists():
            assert path.stat().st_size == int(r["size"])
            assert r["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    print("save CPU s", round(sum(float(r["cpu_seconds"]) for r in records),3),
          "RSS KiB", max(int(r["peak_rss_kib"]) for r in records),
          "file bytes", min(int(r["size"]) for r in records), max(int(r["size"]) for r in records))
    samples = read(root / "draws", commands(EXAMPLE, factor))
    expected = product(CONFIGS, range(8), range(COUNT))
    total = valid = verbs = modals = 0
    for ((s, d), i, n), r in zip(expected, samples, strict=True):
        assert int(r["row"]) == i and int(r["draw"]) == n
        a,b,c = (int(r[k]) for k in ("first", "second", "third"))
        assert all(0 <= k < 21 for k in (a,b,c))
        total += 1
        modal = 16 <= a < 20
        good = modal and b == 8+(i+d) % 8
        modals += modal
        verbs += good
        valid += good and c == 20
    groups = [evaluate(data, (LONG,s,d,i), factor) for (s,d),i in product(CONFIGS, range(8))]
    exact = sum(g[0] for g in groups) / len(groups)
    print("modal, verb, complete, draws", modals, verbs, valid, total)
    print("observed", valid/total, "expected", exact, "difference", valid/total-exact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    factor = select(load(args.root / "development", True))[LONG]
    root = args.root / "sampling"
    if args.save:
        run(root, args.jobs, factor)
    verify(root, factor, load(args.root / "confirmation", False))


if __name__ == "__main__":
    main()
