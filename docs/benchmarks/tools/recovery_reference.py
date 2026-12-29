"""Audit the archived category histories and optionally retrain both orders on CPU."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_category_pairs as p
from recovery.metrics import grouped, transitions

SOURCE = Path(__file__).resolve().parents[1] / "dialog-words/category-pairs.json.gz"
KEYS = tuple(product(("cross", "first"), p.b.SEEDS, p.u.WORLDS))


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        tasks = {(a, s, w): pool.submit(p.one, root, binary, a, s, w)
                 for s, a, w in product(p.b.SEEDS, ("first", "cross"), p.u.WORLDS)}
        return dict(version=1, engine=p.w.engines.digest(binary),
                    runs=[tasks[k].result() for k in KEYS])


def audit(data):
    """Match both the frozen model and unrestricted output at each epoch."""
    if data["version"] != 1 or len(data["engine"]) != 64:
        raise ValueError("unrecognized category archive")
    reference = {(r["arm"], r["seed"]): r for r in p.r.read(SOURCE)["runs"]}
    results = {}
    schedules = {}
    for (arm, seed, world), run in zip(KEYS, data["runs"], strict=True):
        key = (arm + "-" + world, seed)
        old = reference[key]
        if any(run[f] != old[f] for f in ("arm", "seed", "settings", "train", "plan", "final")):
            raise ValueError(f"mismatched run {key}")
        groups = p.content(seed, world)
        seq = p.batches(seed, arm, groups)
        signature = Counter(seq)
        if schedules.setdefault((seed, world), signature) != signature:
            raise ValueError("different batches across orders")
        if (run["train"], run["plan"]) != tuple(map(p.w.sha, p.w.prepare(seq, p.u.EPOCHS))):
            raise ValueError("training sequence changed")
        questions = p.b.questions(p.panel(groups))
        for epoch, (a, b) in enumerate(zip(run["observations"], old["observations"], strict=True), 1):
            if a["engine_sha256"] != data["engine"] or any(
                a[k] != b[k] for k in ("questions", "outputs", "options", "sha256", "bytes")
            ):
                raise ValueError(f"unmatched export or predictions {key} {epoch}")
            if epoch not in (6, 8):
                continue
            outputs = p.w.decode(a, questions, p.u.ALPHABET)
            for family in "LR":
                out = results.setdefault((arm, family, epoch), [])
                for block in groups[family + "-new"]:
                    for q in block:
                        out.append(((seed, world, q.prompt), (seed, q.prompt[:2], q.prompt[4:6]),
                                    outputs[q.prompt] == q.answer))
    return results


def both(entries, cue):
    """Require both world-specific answers to the same L question."""
    filtered = []
    for (seed, world, prompt), _, hit in entries:
        category = prompt[2 if prompt[-2:] == prompt[:2] else 6]
        if category in cue:
            filtered.append(((seed, world, prompt), (seed, prompt), hit))
    return grouped(filtered, 2)


def describe(data):
    records = audit(data)
    scores = {}
    for k, entries in records.items():
        scores[k] = ({uid: hit for uid, _, hit in entries}, grouped(entries, 16))
    print("order family unit before retained lost gained missed after total")
    for mode, family in product(("first", "cross"), "LR"):
        for level, unit in enumerate(("answers", "groups")):
            t = transitions(scores[mode, family, 6][level], scores[mode, family, 8][level])
            print(mode, family, unit, t.before, t.retained, t.lost, t.gained, t.missed, t.after, t.total)
    print("order L: both worlds correct per prompt, cue on queried name")
    for mode, cue in product(("first", "cross"), ("MN", "XY")):
        pre, post = (both(records[mode, "L", epoch], cue) for epoch in (6, 8))
        print(mode, cue, transitions(pre, post))
    p.w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    if args.train:
        if args.archive.exists() or args.jobs < 1:
            cli.error("provide a fresh archive and positive worker count")
        p.r.write(args.archive, train(args.train, args.binary, args.jobs))
    describe(p.r.read(args.archive))
