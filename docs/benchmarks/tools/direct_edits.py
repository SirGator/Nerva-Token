"""Locate the first changed structural decision under CUDA without comparing weights."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

from direct_data import read
from direct_signal import BOOKS, measure
from direct_plastic import BACKENDS, jobs
from direct_stories import write

REFERENCE = Path(__file__).resolve().parents[1] / "direct-plastic.tsv"
COUNTERS = {"birth": "births", "retire": "removed_cells", "prune": "removed",
            "form": "formed", "relay": "relay_edges"}


def reconstruct(events, curve):
    """Use IDs for initial edges and endpoint tuples for new contacts."""
    history, live, seen = defaultdict(list), {}, set()
    cells = set(range(1000))
    counts = Counter()
    changes = defaultdict(list)
    for r in events:
        u = int(r["update"])
        if not 1 <= u <= 512 or r["event"] not in COUNTERS:
            raise ValueError(f"unknown structural decision {r}")
        changes[u].append(r)
    for u in range(1, 513):
        for r in changes[u]:
            event, identity = r["event"], int(r["id"])
            if event in ("birth", "relay") and u > 256:
                raise ValueError("late birth")
            counts[event] += 1
            if event == "birth":
                if identity != 999 + counts[event]:
                    raise ValueError("neuron ID reuse")
                cells.add(identity)
                item = identity
            elif event == "retire":
                if identity < 270 or identity not in cells:
                    raise ValueError("lost port or absent cell")
                cells.remove(identity)
                item = identity
            elif event == "prune":
                if identity in seen or identity < 1:
                    raise ValueError("invalid removal")
                seen.add(identity)
                item = identity if identity <= 16000 else live.pop(identity)
            else:
                x, y = int(r["source"]), int(r["target"])
                if (identity != 16000 + counts["form"] + counts["relay"]
                        or x not in cells or y not in cells
                        or (event == "form" and (x < 270 or not 135 <= y < 270 or u % 16))):
                    raise ValueError(f"invalid addition {r}")
                item = (x, y)
                live[identity] = item
            history[u, event].append((identity, item))
        if u in (256, 512):
            r = curve[u]
            if (len(cells) != int(r["cells"])
                    or any(counts[k] != int(r[col]) for k, col in COUNTERS.items())):
                raise ValueError("edits do not reproduce the original counts")
    return history, set(range(1, 16001)) - seen, Counter(live.values())


def differences(a, b):
    x, y = a[0], b[0]
    by_id, decisions = [], defaultdict(list)
    for u, event in sorted(set(x) | set(y)):
        first, second = x[u, event], y[u, event]
        if sorted(first) != sorted(second):
            by_id.append(u)
        if Counter(item for _, item in first) != Counter(item for _, item in second):
            decisions[event].append(u)
    original = len(a[1] ^ b[1])
    added = sum((a[2] - b[2]).values()) + sum((b[2] - a[2]).values())
    return dict(first_id=min(by_id, default=None), first_decision=min(
        (u for steps in decisions.values() for u in steps), default=None),
        first_form=min(decisions["form"], default=None), first_prune=min(decisions["prune"], default=None),
        differing_initial=original, differing_added=added)


def report(root):
    def group(rows):
        by_key = defaultdict(dict)
        for r in rows:
            key = r["data"], r["seed"], r["backend"]
            t = int(r["updates"])
            if t in by_key[key]:
                raise ValueError("duplicate update")
            by_key[key][t] = r
        return by_key
    curves = read(root / "direct-edits-curves.tsv")
    reference = group(read(REFERENCE))
    runs = group(curves)
    events = defaultdict(list)
    for r in read(root / "direct-edits.tsv"):
        events[r["data"], r["seed"], r["backend"]].append(r)
    if set(reference) != set(runs) or set(events) != set(runs):
        raise ValueError("unmatched trials")
    graphs = {}
    for key, trial in runs.items():
        old = reference[key]
        if (set(old) != set(trial) or any(row[k] != old[t][k] for t, row in trial.items() for k in old[t]
                if k not in ("train_seconds", "elapsed_seconds", "peak_rss_kib"))):
            raise ValueError(f"recording decisions changed result for {key}")
        graphs[key] = reconstruct(events[key], trial)
    for data, seed, *_ in jobs("cpu"):
        print(data, seed, differences(*(graphs[data, seed, b] for b in BACKENDS)))
    print("seconds", sum(float(c[1024]["elapsed_seconds"]) for c in runs.values()),
          "peak KiB", max(int(c[1024]["peak_rss_kib"]) for c in runs.values()))


def run(root, books):
    def series(backend):
        curves, events = [], []
        for j in sorted(jobs(backend), key=lambda x: (x[1] != "14102", x[0] != "stories")):
            path = root / f"{j[0]}-{j[1]}-{backend}.tsv"
            command = [root / "run", *j[:7]]
            if backend == "cuda":
                command += ["--cuda-batch", "0"]
            command += ["--regions", j[7], path.with_suffix(".free"), "--rows", j[8],
                        "--memory", j[9], "--development", j[10], "--edits", path.with_suffix(".edits")]
            if j[0] == "books":
                command.append(books)
            curves.extend(measure(command, path, dict(layout=j[7], train_rows=j[8], backend=backend)))
            events.extend(dict(data=j[0], seed=j[1], backend=backend, **r) for r in read(path.with_suffix(".edits")))
        return curves, events

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(series, BACKENDS))
    write(root / "direct-edits-curves.tsv", [r for curves, _ in results for r in curves])
    write(root / "direct-edits.tsv", [r for _, events in results for r in events])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    parser.add_argument("--report", type=Path)
    opt = parser.parse_args()
    if opt.report:
        report(opt.report)
        return
    for book, digest in BOOKS.items():
        if hashlib.sha256((opt.books / f"pg{book}.raw").read_bytes()).hexdigest() != digest:
            parser.error(f"unexpected contents for pg{book}")
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "cuda,checkpoint"], check=True)
    root = Path(tempfile.mkdtemp(prefix="nerva-edits-"))
    print(root, flush=True)
    shutil.copy("target/release/examples/neural_signal", root / "run")
    run(root, opt.books)
    report(root)


if __name__ == "__main__":
    main()
