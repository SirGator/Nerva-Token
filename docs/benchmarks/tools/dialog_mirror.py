"""Vary only which reversed-identifier samples enter the same gradient update."""

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import dialog_lexicon as lex
import dialog_roles as archive

base = lex.base
ARMS = ("aligned", "offset")


def reverse(row, template):
    x = row.name
    if len(x) != 2 or x == x[::-1]:
        raise ValueError(f"not a reversible pair {x}")
    pattern = r"\b" + template.name + r"\b"
    if re.sub(pattern, x, template.prompt) != row.prompt:
        raise ValueError("different text surrounding the identifier")
    prompt, n = re.subn(pattern, x[::-1], template.prompt)
    if n != 1:
        raise ValueError("ambiguous identifier")
    return replace(row, prompt=prompt, name=x[::-1])


def samples(arm):
    if arm not in ARMS:
        raise ValueError("unknown placement")
    rows = list(base.task.samples("pair"))
    fixed = set(map(int, lex.selection().splitlines()))
    ids = sorted(range(len(rows)), key=lambda i: base.p.sha(f"mirror/{i}"))
    common = [rows[i] for i in ids if i in fixed]
    variable = [rows[i] for i in ids if i not in fixed]
    assert len(variable) == 2688 and len(common) == 5376
    templates = list(base.task.task.samples("crossed"))
    reverse_rows = [reverse(rows[i], templates[i]) for i in ids if i not in fixed]
    half = 0 if arm == "aligned" else 1344
    for start in range(0, 2688, 8):
        yield from common[2 * start : 2 * start + 16]
        yield from variable[start : start + 8]
        j = (start + half) % 2688
        yield from reverse_rows[j : j + 8]


def corpus(arm):
    rows = list(samples(arm))
    extra = base.prompts()
    assert len(rows) == 10752 and {q.name for q in rows}.isdisjoint(
        q.name for q in base.task.panel()
    )
    assert {q.prompt for q in rows}.isdisjoint(q.prompt for q in extra)
    assert {q.answer for q in rows}.isdisjoint(q.answer for q in extra)
    return "".join(f"{r.prompt}\t{r.answer}\n" for r in rows)


def selection():
    return "".join(f"{i}\n" for i in range(10752) if i % 32 < 16)


def recipe(seed):
    args = lex.recipe(seed, ticks=2)
    args[args.index("--cuda-pad") + 1] = 128
    return args + ["--ordered"]


def prepare(root, binary, arm):
    root.mkdir(exist_ok=False, parents=True)
    (root / "train.tsv").write_text(corpus(arm), encoding="utf-8")
    (root / "words.txt").write_text(selection(), encoding="ascii")
    ports, _ = lex.coverage.read(binary, root / "train.tsv", 256, [], lexicon="words.txt")
    digest = base.p.sha("".join(f"{i}\t{r.text.hex()}\n" for i, r in enumerate(ports)))
    counts = (sum(p.prompt + p.answer for p in ports) - 10752, sum(p.answer for p in ports))
    return digest, counts


COUNTS = (433481, 73043)


def fit(args):
    root = args.train
    ports, counts = prepare(root, args.binary, args.arm)
    if ports != lex.PORTS or counts != COUNTS:
        raise ValueError("the port map or the training budget changed")
    args.label = f"mirror-{args.arm}-{args.seed}"
    args.checkpoint = base.jobs.train(
        root, recipe(args.seed), binary=args.binary, device=args.device, checkpoint_every=6
    )
    with args.checkpoint.with_suffix(".tsv").open() as f:
        curve = list(csv.DictReader(f, delimiter="\t"))
    meta = json.loads(args.checkpoint.with_suffix(".meta").read_text())
    out = base.engines.direct(args, base.prompts())
    out["panel"] = [base.w.base.ALL, base.w.PANEL, base.PANEL]
    out["mirror"] = {
        "arm": args.arm,
        "seed": args.seed,
        "metadata": meta,
        "curve": curve,
        "ports": ports,
    }
    return out


def score(result):
    run = result["mirror"]
    m, c = run["metadata"], run["curve"][-1]
    text = corpus(run["arm"])
    if (
        m["lexicon_sha256"] != base.p.sha(selection())
        or m["sha256"] != result["sha256"]
        or m["engine_sha256"] != result["engine_sha256"]
        or run["ports"] != lex.PORTS
        or m["settings"] != list(map(str, recipe(run["seed"])))
        or int(c["transitions"]) != COUNTS[0] * 18
        or int(c["targets"]) != COUNTS[1] * 18
    ):
        raise ValueError("training or evaluation mismatch")
    pairs = [tuple(s.split("\t")) for s in text.splitlines()]
    base.audit.inspect_run(m, run["curve"], [], pairs, [], "practice")
    print(
        "train",
        run["arm"],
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
    return base.score(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--seed", type=int, default=16464)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    cli.set_defaults(plain=False)
    args = cli.parse_args()
    if args.train:
        if not args.arm or args.archive.exists():
            cli.error("specify --arm and a fresh destination")
        result = fit(args)
        archive.write(args.archive, result)
    if Counter(corpus("aligned").splitlines()) != Counter(corpus("offset").splitlines()):
        raise ValueError("different exposure")
    score(archive.read(args.archive))
