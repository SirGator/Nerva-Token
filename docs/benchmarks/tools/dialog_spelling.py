"""Follow literal name production, bare commands and German Python prompts in one graph."""

import argparse
import csv
import json
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import dialog_lexicon as lex
import dialog_roles as archive

base = lex.base
p = base.p
ARMS = ("first", "mixed", "last", "review")
EPOCHS = (6, 12, 18)
FULL = (0, 8064)
COPY = (8064, 10752)
BARE = (10752, 13440)


def brief(row, style):
    cmd = p.requests(row.name, row.n)[p.OPS.index(row.op)][style]
    return replace(row, prompt=cmd, key="short-" + row.key)


def examples():
    full = list(base.task.samples("pair"))
    spelled = [x for x in full if len(x.name) == 2]
    assert len(spelled) == 2688
    for q in full:
        yield q.prompt, q.answer
    for q in spelled:
        yield q.name, q.name
    for i, r in enumerate(spelled):
        q = brief(r, i % 3)
        yield q.prompt, q.answer


def corpus():
    rows = list(examples())
    text = "".join(f"{q}\t{a}\n" for q, a in rows)
    panel = [*base.task.panel(), *commands()]
    assert len(rows) == BARE[1] and text.startswith(base.corpus("pair"))
    assert {q for q, _ in rows}.isdisjoint(x.prompt for x in panel)
    assert {a for _, a in rows}.isdisjoint(x.answer for x in panel)
    assert {x.name for x in panel}.isdisjoint(base.task.names("pair"))
    assert len(dict(rows)) == len(set(rows))
    return text


def lessons(arm):
    c, b, f = [COPY] * 3, [BARE] * 3, [FULL]
    if arm == "first":
        return [c] * 6 + [b] * 6 + [f] * 6
    if arm == "last":
        return [f] * 6 + [b] * 6 + [c] * 6
    if arm == "mixed":
        return [[COPY, BARE, (j, j + 2688)] for _ in range(6) for j in (0, 2688, 5376)]
    if arm == "review":
        return (
            [c] * 3
            + [b] * 3
            + [[COPY, BARE]] * 6
            + [[COPY, BARE, FULL] if i % 2 else [FULL] for i in range(6)]
        )
    raise ValueError(arm)


def recipe(seed, ticks=2, wait=0):
    if ticks not in (1, 2) or wait not in (0, 1, 2):
        raise ValueError("unexpected time scale")
    args = lex.recipe(seed, ticks=2)
    args[5] = ticks
    return args + ["--lessons", "stages"] + (["--response-wait", wait] if wait else [])


def commands():
    return [brief(q, (i // 16 + i // 2 % 8) % 3) for i, q in enumerate(base.task.panel())]


def probes():
    seen = sorted(set(base.task.names("pair")))
    new = [q.name for q in base.task.panel() if q.op == "+"]
    assert len(seen) == 544 and len(new) == 64
    names = [SimpleNamespace(key="copy-" + s, prompt=s, limit=8) for s in seen + new]
    return [*names, *commands(), *base.task.panel()]


def prepare(root, binary, arm):
    root.mkdir(exist_ok=False, parents=True)
    (root / "train.tsv").write_text(corpus(), encoding="utf-8")
    (root / "words.txt").write_text(lex.selection(), encoding="ascii")
    (root / "stages").write_text(base.audit.lesson_text(lessons(arm), BARE[1]), encoding="ascii")
    ports, _ = lex.coverage.read(binary, root / "train.tsv", 256, [], lexicon="words.txt")
    digest = p.sha("".join(f"{i}\t{r.text.hex()}\n" for i, r in enumerate(ports)))
    counts = (sum(r.prompt + r.answer for r in ports) - BARE[1], sum(r.answer for r in ports))
    if digest != lex.PORTS:
        raise ValueError("direct ports changed")
    return counts


COUNTS = (395917, 80874)


def fit(args):
    root = args.train
    if prepare(root, args.binary, args.arm) != COUNTS:
        raise ValueError("the training budget changed")
    path = base.jobs.train(
        root,
        recipe(args.seed, args.ticks, args.wait),
        binary=args.binary,
        device=args.device,
        checkpoint_every=6,
    )
    return capture(args, path)


def capture(args, path):
    root = path.parent
    args.label = f"spelling-{args.arm}-{args.seed}-{args.ticks}-{args.wait}"
    if args.wait:
        args.response_wait = args.wait
    with path.with_suffix(".tsv").open() as f:
        curve = list(csv.DictReader(f, delimiter="\t"))
    meta = json.loads(path.with_suffix(".meta").read_text())
    trajectory = []
    with tempfile.TemporaryDirectory() as d:
        for i in EPOCHS:
            args.checkpoint = Path(d) / f"{i}.nvt"
            subprocess.run(
                [args.binary, "freeze", root / "snapshots" / f"epoch-{i:06}.nvs", args.checkpoint],
                check=True,
            )
            trajectory.append(base.engines.direct(args, probes()))
    args.checkpoint = path
    out = base.engines.direct(args, base.prompts())
    out["panel"] = [base.w.base.ALL, base.w.PANEL, base.PANEL]
    out["spelling"] = {
        "arm": args.arm,
        "seed": args.seed,
        "ticks": args.ticks,
        "wait": args.wait,
        "metadata": meta,
        "curve": curve,
        "ports": lex.PORTS,
        "trajectory": trajectory,
    }
    return out


def program_pairs(questions, records):
    grades = [p.grade(q, row) for q, row in zip(questions, records, strict=True)]
    return [sum(g[k] for g in grades) for k in ("name", "op", "number", "correct")] + [
        sum(a[k] * b[k] for a, b in zip(grades[::2], grades[1::2], strict=True))
        for k in ("name", "correct")
    ]


def copies(questions, records):
    starts = 0
    success = []
    for q, r in zip(questions, records, strict=True):
        if (
            (q.key, q.prompt) != (r["key"], r["prompt"])
            or not 1 <= r["tokens"] <= q.limit
            or r["stop"] not in ("stop", "length", "invalid")
        ):
            raise ValueError("unexpected copy response")
        starts += r["text"].startswith(q.prompt)
        success.append(r["text"] == q.prompt and r["stop"] == "stop")
    return starts, sum(success), success


def score(result):
    run = result["spelling"]
    m, c = run["metadata"], run["curve"][-1]
    t, a = COUNTS
    if (
        m["lexicon_sha256"] != p.sha(lex.selection())
        or m["sha256"] != result["sha256"]
        or m["engine_sha256"] != result["engine_sha256"]
        or run["ports"] != lex.PORTS
        or m["settings"] != list(map(str, recipe(run["seed"], run["ticks"], run["wait"])))
        or int(c["transitions"]) != t * 18 - 12 * lex.COUNTS["pair"][0]
        or int(c["targets"]) != a * 18 - 12 * lex.COUNTS["pair"][1]
    ):
        raise ValueError("training or evaluation mismatch")
    base.audit.inspect_run(
        m, run["curve"], [], list(examples()), [], "practice", lessons=lessons(run["arm"])
    )
    print(
        "train",
        run["arm"],
        run["ticks"],
        run["wait"],
        run["seed"],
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
    questions = probes()
    print(
        "epoch copy-prefix/-complete seen/new, new-pairs, bare and full name/op/number/correct/both-name/both-correct"
    )
    for step, obs in zip(EPOCHS, run["trajectory"], strict=True):
        if (
            obs["engine_sha256"] != result["engine_sha256"]
            or obs["options"] != result["options"]
            or not all(obs[k] > 0 for k in ("elapsed_s", "cpu_s", "peak_rss_kib"))
        ):
            raise ValueError("inconsistent diagnostic run")
        rows = obs["records"]
        if step == EPOCHS[-1] and (
            obs["sha256"] != result["sha256"] or result["records"][-512:] != rows[-512:]
        ):
            raise ValueError("last probe and complete panel differ")
        seen = copies(questions[:544], rows[:544])
        novel = copies(questions[544:608], rows[544:608])
        pairs = sum(x and y for x, y in zip(novel[2][::2], novel[2][1::2], strict=True))
        print(
            step,
            *seen[:2],
            *novel[:2],
            pairs,
            *program_pairs(questions[608:1120], rows[608:1120]),
            *program_pairs(questions[1120:], rows[1120:]),
        )
    return base.score(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--seed", type=int, default=16464)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--ticks", type=int, choices=(1, 2), default=2)
    cli.add_argument("--wait", type=int, choices=(0, 1, 2), default=0)
    cli.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    cli.set_defaults(plain=False)
    args = cli.parse_args()
    if args.train:
        if not args.arm or args.archive.exists():
            cli.error("specify --arm and a fresh destination")
        data = fit(args)
        archive.write(args.archive, data)
    score(archive.read(args.archive))
