"""Measure word occurrence and four-character repetition after free BPE feedback."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import hashlib
import re
import shutil
import subprocess
import tempfile

from direct_data import read
from direct_signal import BOOKS
from direct_stories import measure, write

MODES = {"greedy": [], "native": ["1", "1"], "p90": ["1", "0.9"]}
LENGTH = 256
PROMPTS = 16


def body(books, number):
    raw = (books / f"pg{number}.raw").read_bytes()
    if hashlib.sha256(raw).hexdigest() != BOOKS[number]:
        raise ValueError(f"unmatched source pg{number}")
    text = raw.decode().split("*** START OF THE PROJECT GUTENBERG EBOOK ", 1)[1].split("\n", 1)[1]
    text = text.split("*** END OF THE PROJECT GUTENBERG EBOOK ", 1)[0].replace("‘", "'").replace("’", "'")
    lower = text.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"))
    return re.sub("[^a-z.,!?:;'-]+", " ", lower).lstrip()[8192:]


def cases(train, valid):
    prompts = []
    for i in range(PROMPTS):
        # The same predetermined windows in the validation book for all runs.
        end = valid.index(" ", 128 + i * 512) + 1
        prefix = valid[valid.index(" ", end - 48) + 1:end]
        if len(prefix) < 24 or prefix in train or prefix in prompts:
            raise ValueError(f"overlapping or short prompt {i}")
        prompts.append(prefix)
        yield prefix, valid[end:end+LENGTH]


def metrics(text, lexicon):
    if len(text) != LENGTH:
        raise ValueError(f"expected exactly {LENGTH} characters")
    grams = [text[i:i+4] for i in range(len(text)-3)]
    words = re.findall(r"(?<=[^a-z])[a-z]+(?=[^a-z])", text)
    known = [w for w in words if w in lexicon]
    return dict(repeats=len(grams)-len(set(grams)), grams=len(grams), words=len(words),
                known=len(known), distinct=len(set(known)))


def summary(rows):
    for stage, mode in sorted({(r["stage"], r["mode"]) for r in rows}):
        group = [r for r in rows if (r["stage"], r["mode"]) == (stage, mode)]
        if len(group) != (PROMPTS if stage == "reference" else 3*PROMPTS):
            raise ValueError("incomplete prompt coverage")
        totals = {k: sum(int(r[k]) for r in group) for k in ("repeats", "grams", "words", "known", "distinct")}
        print(stage, mode, f"repeats {totals['repeats']/totals['grams']:.4f}",
              f"known {totals['known']/max(1, totals['words']):.4f}",
              f"different {totals['distinct']/len(group):.3f}", totals)
    print("seconds", sum(float(r["seconds"]) for r in rows), "peak KiB", max(int(r["peak_kib"]) for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    parser.add_argument("--models", type=Path)
    parser.add_argument("--balance", action="store_true", help="compare nine matched feedback-study graphs")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.balance:
        args.models = args.models or Path("../../Messungen/NERVA-Token-Balance-14614")
        seeds, stages = range(14614, 14617), ("1000-1-raw", "1730-2-raw", "526-2-loop")
    else:
        args.models = args.models or Path("../../Messungen/NERVA-Token-Prose-14304")
        seeds, stages = range(14304, 14307), ("1024", "4096")
    train, valid = body(args.books, 11), body(args.books, 12)
    lexicon = set(re.findall("[a-z]+", train))
    samples = list(cases(train, valid))
    if args.report:
        rows = read(args.report)
        seen = set()
        for row in rows:
            key = row["stage"], row["seed"], row["mode"], row["index"]
            i = int(row["index"])
            if i not in range(PROMPTS):
                raise ValueError("invalid prompt index")
            text = samples[i][1] if row["stage"] == "reference" else row["continuation"]
            if (key in seen
                    or any(int(row[k]) != v for k, v in metrics(text, lexicon).items())):
                raise ValueError("mismatched or duplicate result")
            seen.add(key)
        expected = set(product(stages, map(str, seeds), MODES, map(str, range(PROMPTS))))
        expected.update(("reference", "0", "book", str(i)) for i in range(PROMPTS))
        if seen != expected:
            raise ValueError("unexpected set of checkpoints, decoding options or prompts")
        summary(rows)
        return
    if not args.binary:
        subprocess.run(["cargo", "build", "--release", "--example", "train_neural",
                        "--locked", "--features", "checkpoint"], check=True)
        args.binary = Path("target/release/examples/train_neural")
    def model(s, stage):
        if args.balance:
            return args.models / f"balance-{s}-{stage}.nvt"
        return args.models / f"prose-{s}-0.008-{int(stage)//4}-{stage}.nvt"

    for s, stage in product(seeds, stages):
        if not model(s, stage).is_file():
            raise FileNotFoundError(model(s, stage))
    directory = Path(tempfile.mkdtemp(prefix="nerva-freerun-"))
    print(directory, flush=True)
    binary = directory / "run"
    shutil.copy(args.binary, binary)
    rows = [dict(stage="reference", seed=0, mode="book", index=i, **metrics(anchor, lexicon),
                 continuation="", seconds=0, peak_kib=0) for i, (_, anchor) in enumerate(samples)]

    def generate(job):
        s, stage, mode, i = job
        path = model(s, stage)
        prompt = samples[i][0]
        dest = directory / f"{s}-{stage}-{mode}-{i}.txt"
        settings = MODES[mode]
        flags = settings + [str(14550+i)] if settings else []
        seconds, rss = measure(binary, ["generate", path, prompt, str(LENGTH), *flags], dest)
        text = dest.read_text().removesuffix("\n")[:LENGTH]
        return dict(stage=stage, seed=s, mode=mode, index=i, **metrics(text, lexicon),
                    continuation=text, seconds=f"{seconds:.6f}", peak_kib=rss)

    with ThreadPoolExecutor(args.jobs) as pool:
        rows.extend(pool.map(generate, product(seeds, stages, MODES, range(PROMPTS))))
    output = directory / "results.tsv"
    write(output, rows)
    summary(read(output))


if __name__ == "__main__":
    main()
