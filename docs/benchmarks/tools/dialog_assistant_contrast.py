"""Replay the exact same grouped dialogue lessons with distinct contrast objectives."""

import argparse
import hashlib
import tempfile
from collections import Counter
from itertools import chain
from pathlib import Path

import dialog_assistant_joint as joint

trainer, b, t = joint.trainer, joint.b, joint.t
BASE = trainer.VOCAB.with_name("contrast-lengths.json.gz")
SIGNATURE = "19b56cc7f8f99d3daffb149c399ee2e9dde91f8b691efe9a47711574cd044cc1"
ARMS = {"quartets": (0, 0), "first": (1, 3), "span": (9, 1)}
SIMPLE = ("word", "change", "evidence", "order")
SYNTH = 12288
SIZE = 12544
BATCH = 64


def settings(arm, seed):
    args = trainer.recipe("all", seed) + ["--ordered", "--lessons", "plan.txt"]
    cap, weight = ARMS[arm]
    if cap:
        # The 256 read questions are ordered individually by length. Pairing
        # refers to the resulting order, not adjacent original line numbers.
        args += ["--contrast-prefix", cap, weight, 1, "--contrast-order", "0,1"]
    return args


def same_length_pairs(lengths):
    return sorted(range(SYNTH, SIZE), key=lengths.__getitem__)


def encode(data, engine):
    exercises = trainer.lex.exercises(data)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "train.tsv"
        path.write_text(trainer.lex.format_pairs(exercises), encoding="utf-8")
        queries = sorted({text for pair in exercises for text in pair})
        ports, enc = trainer.lex.coverage.read(engine, path, trainer.lex.STANDARD, queries)
    if ports != trainer.expected_ports():
        raise ValueError("wrong tokenizer")
    lengths = [len(enc[q]) + 1 + len(enc[a]) for q, a in exercises]
    targets = [enc[a] + [1] for _, a in exercises]
    # Save only sizes and counts, never text or answer IDs.
    counts = [[0, 0] for _ in lengths]
    seq = [*range(SYNTH), *same_length_pairs(lengths)]
    for i, j in zip(seq[::2], seq[1::2], strict=True):
        if abs(lengths[i] - lengths[j]) > 16:
            raise ValueError("pair exceeds the device padding budget")
        for k, cap in enumerate((1, 9)):
            counts[i][k] = sum(a != c for a, c in zip(targets[i][:cap], targets[j][:cap]))
    return {
        "source": trainer.lex.TRAIN_SHA,
        "lengths": lengths,
        "targets": list(map(len, targets)),
        "mass": counts,
    }


def validate(profile):
    lengths, targets, counts = (profile[k] for k in ("lengths", "targets", "mass"))
    if (
        profile["source"] != trainer.lex.TRAIN_SHA
        or len(lengths) != SIZE
        or sum(lengths) != 386592
        or sum(targets) != 58183
        or any(not 1 <= n < l for n, l in zip(targets, lengths, strict=True))
    ):
        raise ValueError("practice length inventory changed")
    seq = [*range(SYNTH), *same_length_pairs(lengths)]
    if len(counts) != SIZE:
        raise ValueError("wrong number of contrast rows")
    for a, c in zip(seq[::2], seq[1::2], strict=True):
        short, long = counts[a]
        if (
            counts[c] != [0, 0]
            or not 0 <= short <= 1
            or not short <= long <= min(9, targets[a], targets[c])
            or abs(lengths[a] - lengths[c]) > 16
        ):
            raise ValueError("invalid matched target count")
    for k, target in enumerate(((4605, 125), (13465, 809))):
        if (sum(x[k] for x in counts), sum(x[k] for x in counts[SYNTH:])) != target:
            raise ValueError("contrast budget changed")


def outline():
    if trainer.training.digest(BASE) != SIGNATURE:
        raise ValueError("unrecognized grouping inventory")
    info = b.read(BASE)
    validate(info)
    return info


def batches(lengths, seed, epoch):
    indices = [*range(SYNTH), *same_length_pairs(lengths)]
    groups = [indices[i : i + 4] for i in range(0, len(indices), 4)]

    def key(x):
        return hashlib.sha256(f"{seed}/{epoch}/{x}".encode()).digest()

    groups.sort(key=lambda xs: (max(lengths[i] for i in xs), key(xs[0])))
    rows = list(chain.from_iterable(groups))
    updates = [rows[i : i + BATCH] for i in range(0, len(rows), BATCH)]
    return sorted(updates, key=lambda ids: key(f"packet/{ids[0]}"))


def spans(ids):
    for j in range(0, len(ids), 4):
        rows = ids[j : j + 4]
        if rows[0] < SYNTH:
            if rows[0] % 4 or rows != list(range(rows[0], rows[0] + 4)):
                raise ValueError("split quartet")
            yield rows[0], rows[0] + 4
        else:
            for i in rows:
                yield i, i + 1


def schedule(profile, seed):
    validate(profile)
    return [
        [span for batch in batches(profile["lengths"], seed, e) for span in spans(batch)]
        for e in range(1, trainer.STAGES[-1] + 1)
    ]


def plan(profile, lessons, arm):
    cap, weight = ARMS[arm]
    entries = profile["mass"]
    result = []
    for epoch in lessons:
        ids = [i for a, b in epoch for i in range(a, b)]
        if len(ids) != SIZE or sorted(ids) != list(range(SIZE)):
            raise ValueError("incomplete or duplicated practice")
        for j in range(0, SIZE, BATCH):
            rows = ids[j : j + BATCH]
            result.append(
                (
                    sum(profile["lengths"][i] for i in rows),
                    sum(profile["targets"][i] for i in rows),
                    weight * sum(entries[i][int(cap == 9)] for i in rows),
                )
            )
    return result


def exposure(curve, counts):
    begin = presented = targets = 0
    for row in curve:
        end = int(row["update"])
        if not begin < end <= len(counts):
            raise ValueError("incorrect report interval")
        t, n, extra = map(sum, zip(*counts[begin:end], strict=True))
        targets += n
        presented += t
        if (
            int(row["targets"]) != targets
            or int(row["transitions"]) != presented
            or int(row.get("interval_mass", n)) != n + extra
        ):
            raise ValueError("mismatch in input, answer or contrast counts")
        begin = end
    if begin != len(counts):
        raise ValueError("incomplete training")


def matched(tasks, questions, rows):
    ok = b.flags(questions, rows)
    n = Counter()
    for i in range(0, len(ok), 2):
        a, c = questions[i : i + 2]
        if (
            a.task != c.task
            or not a.key.endswith("-0")
            or c.key != a.key[:-1] + "1"
            or a.answer == c.answer
        ):
            raise ValueError("unmatched instruction pair")
        key = "simple" if a.task in tasks else "other"
        n[key] += int(ok[i] and ok[i + 1])
        if key == "other":
            n["other_right"] += int(ok[i]) + int(ok[i + 1])
    return n


def tally(record, panels, epoch=-1):
    answers = record["stages"][epoch]["answers"]
    n = Counter()
    for k in t.HELD:
        part = matched(SIMPLE, panels[k], answers[k])
        n[k] = part["simple"]
        n[k + "_other"] = part["other"]
        n["other_right"] += part["other_right"]
    return n


def criteria(counts):
    a = counts["first"].copy()
    a.subtract(counts["quartets"])
    b = counts["span"].copy()
    b.subtract(counts["first"])
    return (
        a["pair"] >= 24 and a["phrase"] >= 8 and a["other_right"] >= -24,
        b["pair_other"] >= 12 and b["pair"] >= -6,
    )


def check(record, data, info, lessons, verbose=False):
    if record["arm"] not in ARMS:
        raise ValueError("unknown plan")
    exposure(record["curve"], plan(info, lessons, record["arm"]))
    trainer.report(record, data, verbose, setup=settings, lessons=lessons)
    sections = trainer.profiles(data)
    for i, k in enumerate(trainer.STAGES):
        print(record["arm"], k, "matched", dict(tally(record, sections, i)))
    return tally(record, sections)


def compare(folder, data, seed):
    info = outline()
    lessons = schedule(info, seed)
    ref = b.read(folder / f"all-{seed}.json.gz")
    if (ref["arm"], ref["seed"]) != ("all", seed):
        raise ValueError("wrong reference")
    trainer.report(ref, data)
    parts = trainer.profiles(data)
    earlier = joint.summary("all", parts, ref["stages"][-1]["answers"])
    print("all", "matched", dict(tally(ref, parts)))
    values = {}
    for arm in ARMS:
        run = b.read(folder / f"{arm}-{seed}.json.gz")
        if (run["arm"], run["seed"]) != (arm, seed) or any(
            run["meta"][k] != ref["meta"][k] for k in ("engine_sha256", "training_sha256", "device")
        ):
            raise ValueError("changed engine, data or initial graph")
        values[arm] = check(run, data, info, lessons)
        now = joint.summary(arm, parts, run["stages"][-1]["answers"])
        joint.transitions(arm, earlier, now)
        earlier = now
    print("matched", values, "passed", criteria(values))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--seed", type=int, default=trainer.SEED)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--train", type=Path)
    group.add_argument("--evaluate", type=Path)
    args = cli.parse_args()
    directory = args.train or args.evaluate
    if directory:
        if not (args.binary and args.arm) or args.archive.exists():
            cli.error("specify --binary, --arm and a fresh destination")
        profile = outline()
        if encode(args.data, args.binary) != profile:
            raise ValueError("token lengths or comparisons changed")
        lessons = schedule(profile, args.seed)
        if args.train:
            trainer.learn(
                directory,
                args.binary,
                args.arm,
                args.seed,
                args.data,
                setup=settings,
                lessons=lessons,
            )
        run = trainer.examine(
            directory, args.binary, args.arm, args.seed, args.data, setup=settings
        )
        check(run, args.data, profile, lessons, True)
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        b.save(args.archive, run)
    elif args.archive.is_dir():
        compare(args.archive, args.data, args.seed)
    else:
        record = b.read(args.archive)
        profile = outline()
        check(record, args.data, profile, schedule(profile, record["seed"]), True)
