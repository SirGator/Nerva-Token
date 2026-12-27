"""Re-run H108 full with both direct backends and audit the phase transitions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

from direct_data import audit, read
from direct_signal import BOOKS, measure
from direct_stories import write

BACKENDS = ("cpu", "cuda")


def jobs(backend):
    for seed in range(14101, 14104):
        for data, g, t in (("stories", "2", "0.08"), ("books", "3", "0.02")):
            yield (data, str(seed), g, t, "0.008", "cell", "validation", "broad", "2048",
                   "shared", "full", backend)


def compare_reference(directory, reference):
    """Match CPU curves and every continuation against the previous trainer."""
    for new, old in [("direct-plastic.tsv", "h108.tsv"), ("direct-plastic-free.tsv", "h108-free.tsv")]:
        expected = [r for r in read(reference / old)
                    if r.get("development") == "full" or r.get("run", "").endswith("-full")]
        measured = [r for r in read(directory / new)
                    if r.get("backend") == "cpu" or r.get("run", "").endswith("-cpu")]
        def stable(row):
            return sorted((k, v.removesuffix("-cpu") if k == "run" else v) for k, v in row.items()
                          if k not in ("train_seconds", "elapsed_seconds", "peak_rss_kib", "backend"))
        if not measured or sorted(map(stable, measured)) != sorted(map(stable, expected)):
            raise ValueError(f"unmatched CPU replay for {old}")
        print("matched CPU reference", old, len(expected))


def report(directory):
    trials = directory / "direct-plastic.tsv"
    free = directory / "direct-plastic-free.tsv"
    grid = [j for backend in BACKENDS for j in jobs(backend)]
    final = audit(trials, free, grid, "validation")
    records = read(trials)
    paired = {}
    for r in records:
        n = int(r["updates"])
        windows = min(n, 512) // 16
        phase = "Development" if n <= 256 else "Consolidation" if n <= 512 else "FineTuning"
        if (r["phase"] != phase or int(r["windows"]) != windows
                or int(r["observations"]) != 352 * windows
                # Pruning can free a slot while growth is still enabled.
                or not min(n, 64) <= int(r["births"]) <= min(n, 256)
                or int(r["cells"]) > 1064
                or int(r["relay_edges"]) != 2 * int(r["births"])
                or int(r["cells"]) != 1000 + int(r["births"]) - int(r["removed_cells"])
                or int(r["formed"]) != 16 * min(windows, 16) + 8 * max(0, windows - 16)
                or int(r["edges"]) != 16000 + int(r["relay_edges"]) + int(r["formed"]) - int(r["removed"])
                or not 0 <= int(r["surviving"]) <= int(r["formed"])):
            raise ValueError(f"unmatched phase or graph at {r['seed']}, {n}")
        paired.setdefault((r["data"], r["seed"], n), {})[r["backend"]] = r
    for (data, seed, n), pair in paired.items():
        cpu, gpu = pair["cpu"], pair["cuda"]
        if n == 0 and cpu["nll"] != gpu["nll"]:
            raise ValueError("unmatched initial graph loss")
        if n > 256:
            if any(r["births"] != paired[data, seed, 256][b]["births"] for b, r in pair.items()):
                raise ValueError("neurogenesis after development")
        if n == 1024:
            for backend, end in pair.items():
                boundary = paired[data, seed, 512][backend]
                if any(end[k] != boundary[k] for k in ("cells", "edges", "surviving", "removed", "removed_cells")):
                    raise ValueError("structural change during fine tuning")
            print(data, seed, "loss difference", float(gpu["nll"]) - float(cpu["nll"]),
                  "edges", cpu["edges"], gpu["edges"])
    for backend in BACKENDS:
        for data in ("books", "stories"):
            group = [r for r in final if (r["data"], r["backend"]) == (data, backend)]
            print(data, backend, "mean loss", statistics.mean(float(r["nll"]) for r in group),
                  "hits", sum(int(r["hits"]) for r in group),
                  "valid pairs", sum(r.get("valid_pairs", 0) for r in group),
                  "train sec", sum(float(r["train_seconds"]) for r in group),
                  "elapsed sec", sum(float(r["elapsed_seconds"]) for r in group),
                  "max KiB", max(int(r["peak_rss_kib"]) for r in group))


def run(binary, directory, books):
    def series(backend):
        rows, free = [], []
        for j in jobs(backend):
            path = directory / ("-".join(j) + ".tsv")
            command = [binary, *j[:7]]
            if backend == "cuda":
                command += ["--cuda-batch", "0"]
            command += ["--regions", j[7], path.with_suffix(".free"), "--rows", j[8],
                        "--memory", j[9], "--development", j[10]]
            if j[0] == "books":
                command.append(books)
            rows.extend(measure(command, path, dict(layout=j[7], train_rows=j[8], backend=backend)))
            if j[0] == "stories":
                free.extend(dict(run=path.stem, **row) for row in read(path.with_suffix(".free")))
        return rows, free

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(series, BACKENDS))
    write(directory / "direct-plastic.tsv", [r for rows, _ in results for r in rows])
    write(directory / "direct-plastic-free.tsv", [r for _, rows in results for r in rows])
    report(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--compare-h108", type=Path)
    opt = parser.parse_args()
    if opt.report:
        report(opt.report)
        if opt.compare_h108:
            compare_reference(opt.report, opt.compare_h108)
        return
    for book, digest in BOOKS.items():
        if hashlib.sha256((opt.books / f"pg{book}.raw").read_bytes()).hexdigest() != digest:
            parser.error(f"unexpected contents for pg{book}")
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "cuda,checkpoint"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-plastic-"))
    print(directory, flush=True)
    binary = directory / "run"
    shutil.copy("target/release/examples/neural_signal", binary)
    run(binary, directory, opt.books)


if __name__ == "__main__":
    main()
