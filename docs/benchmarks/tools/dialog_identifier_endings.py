"""Teach the same local Python task with or without a final period at fixed exposures."""

import argparse
import csv
import json
import subprocess
import tempfile
from itertools import chain
from pathlib import Path

import dialog_identifier_distance as d
import dialog_identifier_pause as pause
import dialog_roles as r

base = d.base
lex = d.lex
p = d.p
B = 8064
NAMES = ("terminal", "late")
ARMS = ("mix", "alternate", "add", "drop", "parallel")
SAMPLES = (9, 18)
CONTROLS = ("space", "comma", "question")


def corpus():
    return "".join(d.corpus(k) for k in NAMES)


def lessons(arm):
    a, b = (0, B), (B, 2 * B)
    if arm == "add":
        return [[a]] * 9 + [[b]] * 9
    if arm == "drop":
        return [[b]] * 9 + [[a]] * 9
    if arm == "alternate":
        return [[a], [b]] * 9
    if arm in ("mix", "parallel"):
        # Retain exactly one representation of each training example per
        # epoch in mix. In parallel present the same half with both endings.
        h = B // 2
        return [
            [(i, i + h), (B + j, B + j + h)]
            for _ in range(9)
            for i in (0, h)
            for j in (h - i if arm == "mix" else i,)
        ]
    raise ValueError(arm)


def recipe(seed, ticks=2, wait=0):
    return d.recipe(seed, ticks, wait) + ["--lessons", "stages"]


def prepare(root, binary, arm):
    root.mkdir(exist_ok=False, parents=True)
    (root / "train.tsv").write_text(corpus(), encoding="utf-8")
    (root / "words.txt").write_text(lex.selection(), encoding="ascii")
    (root / "stages").write_text(base.audit.lesson_text(lessons(arm), 2 * B), encoding="ascii")
    ports, _ = lex.coverage.read(binary, root / "train.tsv", 256, [], lexicon="words.txt")
    digest = p.sha("".join(f"{i}\t{r.text.hex()}\n" for i, r in enumerate(ports)))
    counts = (sum(r.prompt + r.answer for r in ports) - 2 * B, sum(r.answer for r in ports))
    if digest != lex.PORTS or counts != budget(1):
        raise ValueError("direct ports or token budget changed")


def budget(passes=9, *, turns=1):
    if type(turns) is not int or turns < 1 or 32 % turns:
        raise ValueError("need complete turns in each batch of 32")
    links = 2 * passes * (B - B // turns)
    transitions, targets = (
        passes * (a + b) for a, b in zip(*(d.counts(k) for k in NAMES), strict=True)
    )
    return transitions + links, targets


def scheduled_budget(settings):
    """Count only links that are actually executed between successive requests."""
    if "--turns" not in settings:
        return budget()
    raw = str(settings[settings.index("--turns") + 1])
    counts = tuple(int(i) for i in raw.split(","))
    if any(n <= 0 or 32 % n for n in counts) or max(counts) == 1:
        raise ValueError("invalid turn cycle")
    steps = 18 * B // 32
    links = sum(32 - 32 // counts[j % len(counts)] for j in range(steps))
    t, y = budget()
    return t + links, y


def probes():
    return list(chain(d.questions(), *(pause.questions(k) for k in CONTROLS)))


def fit(args):
    prepare(args.train, args.binary, args.arm)
    path = base.jobs.train(
        args.train,
        recipe(args.seed, args.ticks, args.response_wait),
        binary=args.binary,
        device=args.device,
        checkpoint_every=9,
    )
    return capture(args, path)


def capture(args, path):
    args.label = f"endings-{args.arm}-{args.seed}-t{args.ticks}w{args.response_wait}"
    with path.with_suffix(".tsv").open() as f:
        curve = list(csv.DictReader(f, delimiter="\t"))
    meta = json.loads(path.with_suffix(".meta").read_text())
    with tempfile.TemporaryDirectory() as td:
        args.checkpoint = Path(td) / "half.nvt"
        subprocess.run(
            [
                args.binary,
                "freeze",
                path.parent / "snapshots" / "epoch-000009.nvs",
                args.checkpoint,
            ],
            check=True,
        )
        half = base.engines.direct(args, probes())
    args.checkpoint = path
    out = base.engines.direct(args, base.prompts())
    out["panel"] = [base.w.base.ALL, base.w.PANEL, base.PANEL]
    out["endings"] = {
        "arm": args.arm,
        "seed": args.seed,
        "ticks": args.ticks,
        "wait": args.response_wait,
        "metadata": meta,
        "curve": curve,
        "ports": lex.PORTS,
        "trajectory": [half, base.engines.direct(args, probes())],
    }
    return out


def stats(qs, rows):
    gr = [p.grade(q, rec) for q, rec in zip(qs, rows, strict=True)]
    return {
        "name": sum(g["name"] for g in gr),
        "op": sum(g["op"] for g in gr),
        "number": sum(g["number"] for g in gr),
        "correct": sum(g["correct"] for g in gr),
        "both": sum(a["correct"] * b["correct"] for a, b in zip(gr[::2], gr[1::2], strict=True)),
        "all": d.by_name(qs, gr),
    }


def summarize(records):
    cases = probes()
    if len(cases) != len(records):
        raise ValueError("missing frozen probe")
    parts = {}
    table = {}
    for i, k in enumerate(d.ARMS + CONTROLS):
        part = slice(512 * i, 512 * (i + 1))
        qs = cases[part]
        parts[k] = stats(qs, records[part])
        table[k] = [p.grade(q, row)["correct"] for q, row in zip(qs, records[part], strict=True)]
    for key, keys in (
        ("together", NAMES),
        ("positions", d.ARMS),
        ("punctuation", NAMES + CONTROLS),
    ):
        good = [all(x) for x in zip(*(table[k] for k in keys), strict=True)]
        parts[key] = {
            "correct": sum(good),
            "both": sum(x and y for x, y in zip(good[::2], good[1::2], strict=True)),
            "all": d.by_name(cases[:512], [{"correct": x} for x in good]),
        }
    return parts


def verify(result, *, settings=None):
    block = result["endings"]
    arm = block["arm"]
    m, c = block["metadata"], block["curve"][-1]
    wait = block["wait"]
    if settings is None:
        settings = recipe(block["seed"], block["ticks"], wait)
    options = ["--device", str(m["device"]), "batch"] + (
        ["--response-wait", str(wait)] if wait else []
    )
    if (
        result["options"] != options
        or m["lexicon_sha256"] != p.sha(lex.selection())
        or m["sha256"] != result["sha256"]
        or m["engine_sha256"] != result["engine_sha256"]
        or block["ports"] != lex.PORTS
        or m["settings"] != list(map(str, settings))
        or (int(c["transitions"]), int(c["targets"])) != scheduled_budget(settings)
        or m["checkpoint_every"] != 9
    ):
        raise ValueError("training or evaluation mismatch")
    pairs = [tuple(s.split("\t")) for s in corpus().splitlines()]
    base.audit.inspect_run(m, block["curve"], [], pairs, [], "practice", lessons=lessons(arm))
    take = {}
    for j, run in zip(SAMPLES, block["trajectory"], strict=True):
        if (
            any(run[k] != result[k] for k in ("engine_sha256", "options"))
            or (j == 18 and run["sha256"] != result["sha256"])
            or min(run[k] for k in ("peak_rss_kib", "elapsed_s", "cpu_s")) <= 0
        ):
            raise ValueError("inconsistent observation")
        take[j] = summarize(run["records"])
    return take


def score(result):
    take = verify(result)
    block = result["endings"]
    m, c = block["metadata"], block["curve"][-1]
    print(
        "train",
        block["arm"],
        block["seed"],
        block["ticks"],
        block["wait"],
        c["update"],
        c["transitions"],
        c["targets"],
        c["train_nll"],
        c["neurons"],
        c["edges"],
        m["elapsed_s"],
        m["peak_rss_kib"],
        m["sampled_peak_mib"],
    )
    print("epoch format name op number correct both complete-names complete-pairs zero")
    for j, stats in take.items():
        for k, v in stats.items():
            print(
                j,
                k,
                *(v.get(s, "-") for s in ("name", "op", "number", "correct", "both")),
                *v["all"],
            )
    return base.score(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--seed", type=int, default=16464)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--ticks", type=int, choices=(1, 2, 3), default=2)
    cli.add_argument("--response-wait", type=int, choices=range(4), default=0)
    cli.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    cli.set_defaults(plain=False)
    args = cli.parse_args()
    if args.train:
        if not args.arm or args.archive.exists():
            cli.error("specify --arm and a fresh destination")
        r.write(args.archive, fit(args))
    score(r.read(args.archive))
