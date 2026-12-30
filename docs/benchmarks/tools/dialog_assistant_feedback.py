"""Measure how soon an emitted stimulus reaches the joint German answer neurons."""

import argparse
import base64
import math
from collections import Counter
from pathlib import Path
from statistics import median

import dialog_assistant_signal as s
import dialog_identifier_feedback as f

b, t, trainer = s.b, s.t, s.trainer
STEPS = 4
FILES = Path(__file__).resolve().parents[1] / "dialog-assistant"


def trials(idx):
    """Only requests where changing the instruction changes the first answer token."""
    items = [q for q in t.panel() if "-pair-" in q.key]
    subset = {q.answer for q in items}
    s.check_words({a: idx[a] for a in subset}, subset, trainer.expected_ports())
    for q, p in zip(items[::2], items[1::2], strict=True):
        if q.task != p.task or q.key[:-1] != p.key[:-1] or q.key[-1] + p.key[-1] != "01":
            raise ValueError("unmatched commands")
        i, j = idx[q.answer][0], idx[p.answer][0]
        if i != j:
            yield q, i, j
            yield p, j, i


def requests(rows, wait=0, period=2, gap=0):
    if not 1 <= period <= STEPS or min(wait, gap) < 0 or max(wait, gap) >= 2**32 - 1:
        raise ValueError("invalid input timing")
    suffix = f"\t{gap}" if gap else ""
    return "".join(
        f"{q.prompt.encode().hex()}\t{i}\t{j}\t{wait}\t{STEPS - period}{suffix}\n"
        for q, i, j in rows
    )


def timed_requests(rows, settings):
    delays = trainer.delays(settings)
    return requests(
        rows, delays.get("response_wait", 0), int(settings[5]), delays.get("input_wait", 0)
    )


def capture(record, root, engine, rows):
    m = record["meta"]
    net = root / (trainer.training.recipe_stem(m["settings"]) + ".nvt")
    digest = b.engines.digest
    if digest(net) != m["sha256"] or digest(engine) != m["engine_sha256"]:
        raise ValueError("different engine or model")
    return dict(
        model=digest(net),
        engine=digest(engine),
        **s.paths.replay(
            [engine, "feedback-dialog", net], timed_requests(rows, m["settings"]), f.pack
        ),
    )


def validate(row, tick):
    t, n, rms, high, u, v, aa, ab, ba, bb = row
    if (
        t != tick
        or not 0 <= n <= 642
        or not (0 <= u < 642 and 0 <= v < 642)
        or not all(map(math.isfinite, (aa, ab, ba, bb, rms, high)))
        or not 0 <= rms <= high
        or (n == 0) != (high == 0)
        or (n == 0 and (aa, ab, u) != (ba, bb, v))
        or max(abs(aa - ba), abs(ab - bb)) > high
        or (tick == 0 and n)
    ):
        raise ValueError("invalid branch observation")


def report(probe, record, rows):
    m = record["meta"]
    delays = trainer.delays(m["settings"])
    if (
        m["sha256"] != probe["model"]
        or m["engine_sha256"] != probe["engine"]
        or probe["inputs"] != s.paths.w.sha(timed_requests(rows, m["settings"]))
    ):
        raise ValueError("changed model, time or probe")
    free = {q["key"]: q for q in record["stages"][-1]["answers"]["pair"]}
    if len(free) != 768 or len(rows) != 556:
        raise ValueError("different question panel")
    second = int(m["settings"][5]) + delays.get("output_wait", 0)
    if second > STEPS:
        raise ValueError("time after first stimulus out of range")
    obs = iter(f.FMT.iter_unpack(base64.b64decode(probe["records"], validate=True)))
    counts = Counter()
    maxima = [[] for _ in range(STEPS + 1)]
    for q, i, j in rows:
        actual = free[q.key]["ids"]
        if free[q.key]["prompt_sha256"] != b.sha(q.prompt):
            raise ValueError("different prompt")
        for tick in range(STEPS + 1):
            values = next(obs)
            validate(values, tick)
            _, changed, _, high, u, v, *_ = values
            maxima[tick].append(high)
            counts[tick, "different"] += changed > 0
            counts[tick, "total"] += changed
            counts[tick, "winner"] += u != v
            if tick == 0:
                counts["first"] += u == i
                if u != actual[0]:
                    raise ValueError("CPU and GPU choose different first tokens")
            if tick == second and actual[0] in (i, j):
                counts["checked"] += 1
                if len(actual) < 2 or actual[1] != (u if actual[0] == i else v):
                    raise ValueError("different feedback timing or cross-device choice")
    if next(obs, None) is not None:
        raise ValueError("excess trials")
    print(record["arm"], len(rows), "first", counts["first"], "second verified", counts["checked"])
    for tick in range(STEPS + 1):
        print(
            tick,
            *(counts[tick, k] for k in ("different", "total", "winner")),
            median(maxima[tick]),
            max(maxima[tick]),
        )
    print("costs", probe["costs"])
    return counts


def panel():
    row = b.read(FILES / f"signal-all-{trainer.SEED}.json.gz")
    return list(trials(row["sequences"]))


def control(arm):
    record = b.read(FILES / f"{arm}-{trainer.SEED}.json.gz")
    if record["arm"] != arm or record["meta"]["settings"] != list(
        map(str, trainer.recipe(arm, trainer.SEED))
    ):
        raise ValueError("unmatched control")
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    rows = panel()
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        b.save(
            args.archive,
            {
                arm: capture(control(arm), args.root / f"{arm}-{trainer.SEED}", args.binary, rows)
                for arm in trainer.ARMS
            },
        )
    data = b.read(args.archive)
    if set(data) != set(trainer.ARMS):
        raise ValueError("incomplete controls")
    for arm, probe in data.items():
        report(probe, control(arm), rows)
