"""Vary spacing of identical name exposures in two short cues and full instructions."""

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import dialog_identifier_endings as e
import dialog_roles as r

base, d, lex, p = e.base, e.d, e.lex, e.p
B = e.B
ARMS = ("staged", "mixed", "reverse", "interval", "review", "simultaneous")
FORMATS = ("terminal", "late", "original")
OBS = (6, 12, 18)


def corpus():
    return e.corpus() + base.corpus("pair")


def lessons(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "simultaneous":
        h = B // 3
        return [
            [(k * B + (j + k) % 3 * h, k * B + ((j + k) % 3 + 1) * h) for k in range(3)]
            for j in range(18)
        ]
    plan = {
        "staged": "0" * 6 + "1" * 6 + "2" * 6,
        "reverse": "2" * 6 + "1" * 6 + "0" * 6,
        "mixed": "012" * 6,
        "interval": "0" * 6 + "12" * 6,
        "review": "000111" + "2012" * 3,
    }[arm]
    return [[(int(i) * B, (int(i) + 1) * B)] for i in plan]


def budget(passes=6):
    return tuple(passes * (a + b) for a, b in zip(e.budget(1), lex.COUNTS["pair"], strict=True))


def prepare(root, binary, arm):
    root.mkdir(exist_ok=False, parents=True)
    (root / "train.tsv").write_text(corpus(), encoding="utf-8")
    (root / "words.txt").write_text(lex.selection(), encoding="ascii")
    (root / "stages").write_text(base.audit.lesson_text(lessons(arm), 3 * B), encoding="ascii")
    ports, _ = lex.coverage.read(binary, root / "train.tsv", 256, [], lexicon="words.txt")
    digest = p.sha("".join(f"{i}\t{r.text.hex()}\n" for i, r in enumerate(ports)))
    counts = (sum(r.prompt + r.answer for r in ports) - 3 * B, sum(r.answer for r in ports))
    if digest != lex.PORTS or counts != budget(1):
        raise ValueError("unexpected port assignments or budget")


def fit(args):
    prepare(args.train, args.binary, args.arm)
    path = base.jobs.train(
        args.train,
        e.recipe(args.seed, args.ticks, args.response_wait),
        binary=args.binary,
        device=args.device,
        checkpoint_every=6,
    )
    return capture(args, path)


def capture(args, path, *, study="spacing", probes=None):
    if probes is None:
        probes = [*d.questions(), *base.task.panel()]
    args.label = f"{study}-{args.arm}-{args.seed}-t{args.ticks}w{args.response_wait}"
    with path.with_suffix(".tsv").open() as f:
        curve = list(csv.DictReader(f, delimiter="\t"))
    meta = json.loads(path.with_suffix(".meta").read_text())
    trajectory = []
    with tempfile.TemporaryDirectory() as td:
        for i in OBS:
            if i == OBS[-1]:
                args.checkpoint = path
            else:
                args.checkpoint = Path(td) / f"epoch{i}.nvt"
                subprocess.run(
                    [
                        args.binary,
                        "freeze",
                        path.parent / "snapshots" / f"epoch-{i:06}.nvs",
                        args.checkpoint,
                    ],
                    check=True,
                )
            trajectory.append(base.engines.direct(args, probes))
    out = base.engines.direct(args, base.prompts())
    out["panel"] = [base.w.base.ALL, base.w.PANEL, base.PANEL]
    out[study] = {
        "arm": args.arm,
        "seed": args.seed,
        "ticks": args.ticks,
        "wait": args.response_wait,
        "metadata": meta,
        "curve": curve,
        "ports": lex.PORTS,
        "trajectory": trajectory,
    }
    return out


def summarize(records):
    cases = [*d.questions(), *base.task.panel()]
    if len(cases) != len(records):
        raise ValueError("missing question")
    parts, table = {}, {}
    for j, k in enumerate(d.ARMS + ("original",)):
        part = slice(512 * j, 512 * (j + 1))
        parts[k] = e.stats(cases[part], records[part])
        table[k] = [
            p.grade(q, row)["correct"] for q, row in zip(cases[part], records[part], strict=True)
        ]
    for k, keys in (("together", e.NAMES), ("three", FORMATS), ("all-five", tuple(table))):
        good = [all(x) for x in zip(*(table[s] for s in keys), strict=True)]
        parts[k] = {
            "correct": sum(good),
            "both": sum(a and b for a, b in zip(good[::2], good[1::2], strict=True)),
            "all": d.by_name(cases[:512], [{"correct": x} for x in good]),
        }
    return parts


def verify(result):
    block = result["spacing"]
    m, c = block["metadata"], block["curve"][-1]
    wait = block["wait"]
    options = ["--device", str(m["device"]), "batch"] + (
        ["--response-wait", str(wait)] if wait else []
    )
    if (
        result["options"] != options
        or m["lexicon_sha256"] != p.sha(lex.selection())
        or m["sha256"] != result["sha256"]
        or m["engine_sha256"] != result["engine_sha256"]
        or block["ports"] != lex.PORTS
        or m["settings"] != list(map(str, e.recipe(block["seed"], block["ticks"], wait)))
        or (int(c["transitions"]), int(c["targets"])) != budget()
        or m["checkpoint_every"] != 6
    ):
        raise ValueError("unexpected settings, costs or ports")
    pairs = [tuple(s.split("\t")) for s in corpus().splitlines()]
    base.audit.inspect_run(
        m, block["curve"], [], pairs, [], "practice", lessons=lessons(block["arm"])
    )
    take = {}
    for i, run in zip(OBS, block["trajectory"], strict=True):
        if (
            any(run[k] != result[k] for k in ("engine_sha256", "options"))
            or (i == 18 and run["sha256"] != result["sha256"])
            or min(run[k] for k in ("peak_rss_kib", "elapsed_s", "cpu_s")) <= 0
        ):
            raise ValueError("inconsistent observation")
        take[i] = summarize(run["records"])
    if take[18]["original"] != e.stats(list(base.task.panel()), result["records"][-512:]):
        raise ValueError("inconsistent repeated questions")
    return take


def score(result):
    take = verify(result)
    block = result["spacing"]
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
