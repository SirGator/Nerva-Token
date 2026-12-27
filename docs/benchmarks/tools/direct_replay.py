"""Isolate resident inference changes using the exact same frozen checkpoints."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

from direct_data import read
from direct_stories import measure, write

MODES = ("greedy", "native", "p95", "p90", "p80", "cold")


def compare(seed, cpu, gpu):
    expected = [(s, str(i)) for s in MODES for i in range(128)]
    for rows in (cpu, gpu):
        if [(r["mode"], r["row"]) for r in rows] != expected:
            raise ValueError(f"{seed} incomplete replay")
    if any(a["prompt"] != b["prompt"] for a, b in zip(cpu, gpu)):
        raise ValueError("unmatched prompts")
    for mode in MODES:
        pairs = [(a, b) for a, b in zip(cpu, gpu) if a["mode"] == mode]
        yield dict(seed=seed, mode=mode, prompts=len(pairs),
                   changed=sum(a["continuation"] != b["continuation"] for a, b in pairs),
                   changed_verb_score=sum(a["verb"] != b["verb"] for a, b in pairs),
                   changed_validity=sum(a["valid"] != b["valid"] for a, b in pairs),
                   valid_cpu=sum(int(a["valid"]) for a, b in pairs),
                   valid_gpu=sum(int(b["valid"]) for a, b in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1]
    reference = read(base / "direct-stories.tsv")
    directory = Path(tempfile.mkdtemp(prefix="nerva-replay-"))
    print(directory, flush=True)
    if not args.binary:
        subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                        "--features", "cuda,checkpoint"], check=True)
        args.binary = Path("target/release/examples/neural_signal")
    binary = directory / "run"
    shutil.copy(args.binary, binary)
    table, timings = [], []
    for seed in range(13601, 13604):
        model = args.models / f"stories-{seed}.nvt"
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        rows = {}
        for backend in (("cuda", "cpu") if seed % 2 else ("cpu", "cuda")):
            flags = ["--device", "0"] if backend == "cuda" else []
            path = directory / f"{seed}-{backend}.tsv"
            seconds, rss = measure(binary, [*flags, "--score-stories", model], path)
            rows[backend] = read(path)
            timings.append(dict(seed=seed, backend=backend, seconds=f"{seconds:.6f}",
                                peak_rss_kib=rss, sha256=digest))
        if [dict(seed=str(seed), **r) for r in rows["cpu"]] != [r for r in reference if r["seed"] == str(seed)]:
            raise ValueError("CPU output differs from the original frozen model")
        table.extend(compare(seed, rows["cpu"], rows["cuda"]))
        print(seed, "changed", sum(r["changed"] for r in table if r["seed"] == seed), flush=True)
    write(directory / "direct-replay.tsv", table)
    write(directory / "direct-replay-resources.tsv", timings)
    for mode in MODES:
        print(mode, {key: sum(r[key] for r in table if r["mode"] == mode)
                     for key in list(table[0])[2:]})


if __name__ == "__main__":
    main()
