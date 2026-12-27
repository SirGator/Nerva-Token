"""Measure fixed sparse index reuse and check each validation score and archived byte."""
import argparse
from pathlib import Path
import tempfile

from direct_data import read
from direct_library import measure, verify_files
from direct_stories import write


def compare(original, replay):
    old, new = read(original), read(replay)
    if len(old) != len(new) or len(old) != 12:
        raise ValueError("incomplete learning curves")
    for a, b in zip(old, new):
        if any(a[k] != b[k] for k in a if k not in (
                "train_seconds", "elapsed_seconds", "peak_rss_kib", "samples", "sampled_peak_mib")):
            raise ValueError("different model, token count, loss, hits or phase")
    print("identical", new[-1]["sha256"], "training", new[-1]["train_seconds"], "elapsed",
          new[-1]["elapsed_seconds"], "KiB", new[-1]["peak_rss_kib"], "MiB", new[-1]["sampled_peak_mib"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--original", type=Path, default=Path("../../Messungen/NERVA-Token-Library-14801"))
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_signal"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    reference = args.original / "single-14801.meta"
    if args.report:
        compare(reference, args.report)
        return
    verify_files(args.books, False)
    directory = Path(tempfile.mkdtemp(prefix="nerva-index-"))
    print(directory, flush=True)
    file = directory / "single-14801.nvt"
    command = [args.binary, "--library", "--cuda-reuse", "0", "128", "16", "14801",
               "526", "2", "loop", "single", "validation", args.books, file]
    records = measure(command, file.with_suffix(".tsv"), file)
    write(file.with_suffix(".meta"), records)
    if file.read_bytes() != (args.original / file.name).read_bytes():
        raise ValueError("checkpoint differs")
    compare(reference, file.with_suffix(".meta"))


if __name__ == "__main__":
    main()
