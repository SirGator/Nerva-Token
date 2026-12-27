"""Choose nucleus mass by held-out sentence validity and diversity."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import shutil
import subprocess
import tempfile

from direct_data import read
from direct_stories import measure, write


def evaluate(directory, binary, args):
    p, seed, split, trial = args
    graph = directory / f"stories-{seed}.nvt"
    output = binary.parent / f"{split}-{seed}-{p}-{trial}.tsv"
    start = (14000 if split == "validation" else 16000) + 200 * trial
    sec, rss = measure(binary, ["--draw-stories", graph, split, str(p), str(start)], output)
    data = read(output)
    if [int(r["row"]) for r in data] != list(range(64 if split == "validation" else 128)):
        raise ValueError("unexpected prompts")
    valid = [r for r in data if r["valid"] == "1"]
    diversity = {tuple(r["continuation"].split()[1:7]) for r in valid}
    pairs = sum(int(a["valid"]) * int(b["valid"]) for a, b in zip(data[::2], data[1::2]))
    return dict(p=p, seed=seed, split=split, trial=trial, draw_start=start, count=len(data),
                valid=len(valid), correct_verb=sum(int(r["verb"]) for r in data),
                pairs=pairs, middles=len(diversity), seconds=f"{sec:.6f}", peak_rss_kib=rss)


def rank(rows):
    valid, n = sum(r["valid"] for r in rows), sum(r["count"] for r in rows)
    d = sum(r["middles"] for r in rows)
    ok = 100 * valid >= 95 * n
    return ok, d if ok else valid, valid if ok else d, -rows[0]["p"]


def report(rows):
    print(rows[0]["split"], rows[0]["p"],
          *[sum(r[k] for r in rows) for k in ("valid", "count", "correct_verb", "pairs")],
          "mean different", sum(r["middles"] for r in rows)/len(rows),
          "min", min(r["middles"] for r in rows), "max", max(r["middles"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    opt = parser.parse_args()
    subprocess.run(["cargo", "build", "--locked", "--release", "--features", "checkpoint",
                    "--example", "neural_signal"], check=True)
    binary = Path(tempfile.mkdtemp(prefix="story-sampling-")) / "run"
    print(binary.parent, flush=True)
    shutil.copy("target/release/examples/neural_signal", binary)
    ps = [0.2, 0.35, 0.5, 0.6, 0.7]
    with ThreadPoolExecutor(opt.jobs) as pool:
        def run(configs):
            return list(pool.map(lambda args: evaluate(opt.directory, binary, args), configs))
        rows = run(product(ps, range(13601, 13604), ["validation"], range(4)))
        groups = [[r for r in rows if r["p"] == p] for p in ps]
        for group in groups:
            report(group)
        best = max(groups, key=rank)[0]["p"]
        print("selected", best, flush=True)
        test = run(product([best], range(13601, 13604), ["test"], range(8)))
    report(test)
    result = binary.parent / "summary.tsv"
    write(result, rows + test)
    if opt.archive:
        def stable(path):
            return [{k: v for k,v in row.items() if k not in ("seconds", "peak_rss_kib")} for row in read(path)]
        if stable(result) != stable(opt.archive):
            raise ValueError("diversity scores changed")


if __name__ == "__main__":
    main()
