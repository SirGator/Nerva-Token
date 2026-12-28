"""Save direct word graphs and independently sample whole continuations."""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from direct_local_pairing import EXAMPLE, collect, execute, read
from direct_local_distribution import LONG, ROOT, TEST, load, select, evaluate

COUNT = 128


@dataclass(frozen=True)
class Study:
    seeds: range
    arm: str
    factor: float
    spacing: tuple = ()

    @property
    def configs(self):
        return tuple(product(self.seeds, (0, 3)))

    def save_args(self, s, d):
        if self.spacing:
            return ("spacing", s, d, *self.spacing, "save", name(s, d))
        return ("save", s, d, 0.5, 256, name(s, d))


def name(s, d):
    return f"animals-{s}-{d}.nvt"


def run(root, jobs, study):
    root.mkdir(exist_ok=False)
    exe = EXAMPLE.resolve()

    def save(case):
        s, d = case
        path = Path(name(s, d))
        command = (exe, "--local-pairing", "transfer", *study.save_args(s, d))
        out, resource = execute(command)
        assert not out
        return dict(resource, size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    with chdir(root), ThreadPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(save, study.configs))
        with Path("models.tsv").open("x") as f:
            writer = csv.DictWriter(f, fieldnames=records[0], delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        collect(Path("draws"), commands(exe, study), jobs)


def commands(exe, study):
    return [(exe, "--local-pairing", "transfer", "sample", name(s,d), COUNT, study.factor, (s << 8)+d)
            for s,d in study.configs]


def verify(root, study, data):
    with (root / "models.tsv").open() as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    for r, (s,d) in zip(records, study.configs, strict=True):
        assert r["command"] == "--local-pairing transfer " + " ".join(map(str, study.save_args(s, d)))
        assert int(r["size"]) > 0 and len(bytes.fromhex(r["sha256"])) == 32
        path = root / name(s,d)
        if path.exists():
            assert path.stat().st_size == int(r["size"])
            assert r["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    print("save CPU s", round(sum(float(r["cpu_seconds"]) for r in records),3),
          "RSS KiB", max(int(r["peak_rss_kib"]) for r in records),
          "file bytes", min(int(r["size"]) for r in records), max(int(r["size"]) for r in records))
    samples = read(root / "draws", commands(EXAMPLE, study))
    expected = product(study.configs, range(8), range(COUNT))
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
    groups = [evaluate(data, (study.arm,s,d,i), study.factor) for (s,d),i in product(study.configs, range(8))]
    exact = sum(g[0] for g in groups) / len(groups)
    print("modal, verb, complete, draws", modals, verbs, valid, total)
    print("observed", valid/total, "expected", exact, "difference", valid/total-exact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--spacing", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.spacing:
        import direct_local_spacing as timing
        base = args.root or timing.ROOT
        choice = timing.select(timing.load(base)[1])
        study = Study(timing.TEST, timing.tag(choice), timing.FACTOR, choice)
        data = timing.load(base, choice)[1]
    else:
        base = args.root or ROOT
        factor = select(load(base / "development", True))[LONG]
        study = Study(TEST, LONG, factor)
        data = load(base / "confirmation", False)
    root = base / "sampling"
    if args.save:
        run(root, args.jobs, study)
    verify(root, study, data)


if __name__ == "__main__":
    main()
