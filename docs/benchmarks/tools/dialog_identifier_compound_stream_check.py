"""Repeat single and paired practice on independent graphs and natural wording."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dialog_identifier_compound_background as b
import dialog_identifier_compound_transfer_language as fresh

h, x, r = b.h, b.x, b.r
SEEDS = range(17028, 17034)
ARMS = ("mix", "stream")
PILOT = x.SEED


def panel():
    original = h.ref.items()
    return [
        replace(q, prompt=("" if key == "baseline" else h.PREFIXES[key]) + q.prompt)
        for key in b.CONTEXTS
        for q in original
    ] + fresh.items()


def conversations():
    # 12 independent conversations. Rotate the orientations, punctuation and
    # operations so that eight different tasks fall into each conversation.
    tasks = h.ref.items()
    return [tasks[4 * (8 * (k // 4) + i) + (k + i) % 4] for k, i in product(range(12), range(8))]


def probe(model, root, binary, seed):
    arm = model["arm"]
    x.verify(model, seed=seed)
    meta = model["meta"]
    path = root / (x.base.jobs.recipe_stem(x.recipe(arm, seed=seed)) + ".nvt")
    if (h.engines.digest(binary), h.engines.digest(path)) != (
        meta["engine_sha256"],
        meta["sha256"],
    ):
        raise ValueError("unmatched graph")
    args = SimpleNamespace(
        binary=binary, label=f"stream-check-{arm}-{seed}", checkpoint=path, plain=False, device=0
    )
    return {
        "panel": h.engines.direct(args, panel()),
        "carry": h.engines.direct(args, conversations(), turns=8),
    }


@lru_cache(maxsize=1)
def vocabulary():
    root = Path(__file__).resolve().parents[1] / "dialog-lexicon"
    vocab = r.read(b.file(root, "mix", True))["vocab"]
    h.check(vocab, h.ref.items())
    return vocab["ports"]


def verify_eval(meta, evaluation, turns):
    expected = ["--device", "0", "batch"]
    if turns > 1:
        expected.append("--carry")
    if (
        evaluation["options"] != expected
        or evaluation.get("turns", 1) != turns
        or any(evaluation[k] != meta[k] for k in ("engine_sha256", "sha256", "bytes"))
        or min(evaluation[k] for k in ("cpu_s", "elapsed_s", "peak_rss_kib")) <= 0
    ):
        raise ValueError("incorrect checkpoint or generation options")
    ports = vocabulary()
    for row in evaluation["records"]:
        ids = row["ids"]
        if (
            row["tokens"] != len(ids)
            or not 1 <= len(ids) <= 32
            or row["prompt_tokens"] < 1
            or not all(2 <= j < 514 for j in ids[:-1])
            or not 0 <= ids[-1] < 514
            or row["stop"] == "stop"
            and ids[-1] != 1
            or row["stop"] == "length"
            and (len(ids) != 32 or ids[-1] < 2)
        ):
            raise ValueError("invalid emitted sequence")
        data = bytes.fromhex("".join(ports[j] for j in ids))
        invalid = row["stop"] == "invalid"
        if (
            row["text"] != data.decode("utf-8", errors="replace" if invalid else "strict")
            or invalid
            and (
                row.get("raw_hex") != data.hex() or (ids[-1] != 0 and row["text"].encode() == data)
            )
        ):
            raise ValueError("emitted token IDs disagree with text")
    return evaluation["records"]


def measure(model, extra, seed, pilot=None):
    if model["arm"] not in ARMS:
        raise ValueError("wrong instruction condition")
    arm, meta = model["arm"], model["meta"]
    common, stages = x.verify(model, seed=seed)
    rows = verify_eval(meta, extra["panel"], 1)
    if len(rows) != 576:
        raise ValueError("incomplete prompt set")
    carried = verify_eval(meta, extra["carry"], 8)
    old = {v["key"]: v for v in model["final"]["records"]}
    if rows[:96] != [old[q.key] for q in h.ref.items()]:
        raise ValueError("changed baseline")
    questions = panel()
    if seed == PILOT:
        if (
            pilot is None
            or pilot["model"] != meta["sha256"]
            or pilot["engine"] != meta["engine_sha256"]
        ):
            raise ValueError("need matching history replay")
        previous = {
            k: outputs
            for (k, mode, n), outputs in h.parse(pilot, h.ref.items())
            if mode == "intact"
        }
    flags = {}
    counts = Counter(shared=common, groups=stages["final"]["novel", "together"][1])
    for i, k in enumerate(b.CONTEXTS):
        sl = slice(96 * i, 96 * (i + 1))
        c, flags[k] = h.ref.measure(rows[sl], questions=questions[sl])
        counts[k] = c["strict"]
        if seed == PILOT:
            for initial, current in zip(previous[k], rows[sl], strict=True):
                if initial["ids"] != current["ids"] or current["prompt_tokens"] != initial[
                    "prompt_tokens"
                ] + (24 if i else 0):
                    raise ValueError("history replay differs from full prefix")
    counts["joint"], counts["all_four"] = b.intersection(flags)
    last, _ = fresh.measure(rows[-96:])
    for k in (
        "strict",
        "strict_pairs",
        "strict_statement",
        "strict_question",
        "op",
        "name",
        "number",
        "parsed",
    ):
        counts["new_" + k] = last[k]
    items = conversations()
    hits = [bool(x.p.grade(q, row)["correct"]) for q, row in zip(items, carried, strict=True)]
    if carried[::8] != [old[q.key] for q in items[::8]]:
        raise ValueError("first request changed")
    counts["series"] = sum(hits)
    counts["series8"] = sum(all(hits[i : i + 8]) for i in range(0, len(hits), 8))
    print("trial", seed, arm, *(counts[k] for k in METRICS))
    tests = [model[k] for k in ("mid", "final", "shared")] + [extra[k] for k in ("panel", "carry")]
    print(
        "cost",
        seed,
        arm,
        *(meta[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib", "sampled_peak_mib")),
        sum(t["elapsed_s"] for t in tests),
        sum(t["cpu_s"] for t in tests),
        max(t["peak_rss_kib"] for t in tests),
    )
    return counts


METRICS = (
    *b.CONTEXTS,
    "joint",
    "all_four",
    "groups",
    "shared",
    "series",
    "series8",
    "new_strict",
    "new_strict_pairs",
    "new_strict_question",
    "new_strict_statement",
    "new_op",
    "new_name",
    "new_number",
    "new_parsed",
)


def decision(by):
    total = {arm: sum((by[s, arm] for s in SEEDS), Counter()) for arm in ARMS}
    m, st = total["mix"], total["stream"]
    wins = sum(by[s, "stream"]["joint"] > by[s, "mix"]["joint"] for s in SEEDS)
    n = len(SEEDS)
    checks = {
        "joint": st["joint"] >= 40 * n,
        "gain": st["joint"] - m["joint"] >= 16 * n,
        "wins": wins >= 5,
        "baseline": st["baseline"] >= 50 * n,
        "groups": st["groups"] >= 72 * n,
        "shared": st["shared"] >= m["shared"] - 103 * n,
    }
    return total, wins, checks


def saved(directory, arm, seed):
    return directory / f"stream-check-{arm}-{seed}.json.gz"


def run(directory, binary, root, arm, seed):
    directory.mkdir(exist_ok=True, parents=True)
    target = saved(directory, arm, seed)
    if target.exists():
        raise FileExistsError(target)
    archive = (
        b.file(directory, arm) if seed == PILOT else directory / f"compound-{arm}-{seed}.json.gz"
    )
    if not archive.exists():
        if seed == PILOT:
            raise ValueError("the pilot must already be trained")
        r.write(archive, x.train(root, binary, arm, seed=seed))
    model = r.read(archive)
    if model["arm"] != arm:
        raise ValueError("wrong arm")
    extra = probe(model, root, binary, seed)
    pilot = r.read(b.file(directory, arm, True)) if seed == PILOT else None
    measure(model, extra, seed, pilot)
    if seed != PILOT:
        extra["model"] = model
    r.write(target, extra)


def compare(directory, pilot_only=False):
    by = {}
    engines = set()
    print("seed plan", *METRICS)
    seeds = (PILOT,) if pilot_only else (PILOT, *SEEDS)
    for seed, arm in product(seeds, ARMS):
        extra = r.read(saved(directory, arm, seed))
        pilot = None
        if seed == PILOT:
            model = r.read(b.file(directory, arm))
            pilot = r.read(b.file(directory, arm, True))
        else:
            model = extra["model"]
        if model["arm"] != arm:
            raise ValueError("mismatched assignment")
        engines.add(model["meta"]["engine_sha256"])
        by[seed, arm] = measure(model, extra, seed, pilot)
    if len(engines) != 1:
        raise ValueError("changed training engine")
    if pilot_only:
        return by
    totals, wins, checks = decision(by)
    for arm, c in totals.items():
        print("total", arm, *(c[k] for k in METRICS))
    print("primary", all(checks.values()), wins, checks)
    return by


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--arm", choices=ARMS)
    mode.add_argument(
        "--pilot-only", action="store_true", help="audit only the two archived pilot runs"
    )
    cli.add_argument("--seed", type=int, choices=(PILOT, *SEEDS))
    args = cli.parse_args()
    fresh.check_split()
    if args.arm:
        if not (args.binary and args.root and args.seed):
            cli.error("specify --binary, --root, and --seed")
        run(args.directory, args.binary, args.root, args.arm, args.seed)
    else:
        compare(args.directory, pilot_only=args.pilot_only)
