"""Alter the order of whole clauses while preserving every lesson's tokens and targets."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import dialog_assistant_wording as d

trainer, b, t = d.trainer, d.b, d.t
lex = trainer.lex
ARMS = ("all", "simple", "extended")
COUNTS = {
    "all": {},
    "simple": {"word": 192, "expression": 384},
    "extended": {"word": 192, "expression": 384, "identifier": 384},
}


def select(arm, q):
    if arm not in ARMS:
        raise ValueError("unexpected training")
    if arm == "all" or q.task not in COUNTS[arm]:
        return False
    index, style, _, _ = map(int, q.key.split("-")[2:])
    if q.task == "expression":
        g, n = t.bindings(False)[index]
        return style % 2 == 0 and (n - 1 - g) % 3 == 1
    i, j = t.pairs(False)[index]
    return (j - i) % 2 == 0 and (style == 0 if q.task == "word" else (index + style) % 2 == 0)


def invert(q):
    if q.task == "word":
        a, z = q.prompt.split(". ", 1)
        if not a.startswith("Nenne das ") or not z.endswith("?"):
            raise ValueError("wrong selection lesson")
        text = z + " " + a + "."
    else:
        suffix = "Nur den Python-Ausdruck."
        if not q.prompt.endswith(". " + suffix):
            raise ValueError("wrong expression lesson")
        text = suffix + " " + q.prompt.removesuffix(" " + suffix)
    return replace(q, prompt=text)


def fresh():
    out = {k: [] for k in ("extra", "reverse")}
    for q in d.panels()["source"]:
        if q.task == "word":
            head, rest = q.prompt.split(". ", 1)
            head = head.replace("Nenne das ", "Gib nur das ") + " zurück."
            a, z = head, rest
        else:
            a = q.prompt.removesuffix(" Nur den Python-Ausdruck.")
            z = "Gib nur den Ausdruck in Python aus."
        out["extra"].append(replace(q, prompt=a + " " + z))
        out["reverse"].append(replace(q, prompt=z + " " + a))
    return out


def changed(arm):
    updates = Counter()
    out = []
    for q in t.training():
        if select(arm, q):
            updates[q.task] += 1
            q = invert(q)
        out.append(q)
    prompts = {q.prompt for q in out}
    checks = {q.prompt for v in [*d.panels().values(), *fresh().values()] for q in v}
    if (
        updates != COUNTS[arm]
        or len(prompts) != len(out)
        or len(checks) != 1728
        or prompts & (checks | {q.prompt for q in t.panel()})
    ):
        raise ValueError("wrong exposure or a training/test collision")
    return out


def material(arm, data):
    if arm == "all":
        return lex.exercises(data)
    original = lex.exercises(data)
    new = [(q.prompt, q.answer) for q in changed(arm)] + original[len(t.training()) :]
    if (
        len(new) != 12544
        or len({q for q, _ in new}) != len(new)
        or [a for _, a in new] != [a for _, a in original]
    ):
        raise ValueError("changed size, targets or order")
    return new


def check_tokens(arm, indices, ports):
    changes = [
        (q.prompt, r.prompt)
        for q, r in zip(t.training(), changed(arm), strict=True)
        if q.prompt != r.prompt
    ]
    d.signal.check_words(indices, {text for pair in changes for text in pair}, ports)
    if any(Counter(indices[old]) != Counter(indices[new]) for old, new in changes):
        raise ValueError("not a permutation of the original inputs")


def encode(arm, engine, data):
    rows = material(arm, data)
    modified = sorted(
        {
            text
            for (a, _), (z, _) in zip(lex.exercises(data), rows, strict=True)
            if a != z
            for text in (a, z)
        }
    )
    with TemporaryDirectory() as folder:
        source = Path(folder) / "train.tsv"
        source.write_text(lex.format_pairs(rows), encoding="utf-8")
        ports, index = lex.coverage.read(engine, source, lex.STANDARD, modified)
    if ports != trainer.expected_ports():
        raise ValueError("vocabulary or port counts changed")
    check_tokens(arm, index, ports)
    return index


def settings(arm, seed):
    if arm not in ARMS:
        raise ValueError("unexpected training")
    return trainer.recipe("all", seed)


def train(root, engine, arm, seed, data):
    if arm == "all":
        raise ValueError("use the archived all graph")
    encode(arm, engine, data)
    trainer.learn(root, engine, arm, seed, data, setup=settings, material=partial(material, arm))


def collect(archive, root, engine, arm, seed, data, *, baseline=None):
    if archive.exists():
        raise FileExistsError(archive)
    if (arm == "all") != (baseline is not None):
        raise ValueError("only the original graph takes a baseline")
    r = (
        b.read(baseline)
        if baseline
        else trainer.examine(root, engine, arm, seed, data, setup=settings)
    )
    src = root / (trainer.training.recipe_stem(settings(arm, seed)) + ".nvt")
    test = d.capture(r, root, engine)
    extra = trainer.assay(src, fresh(), engine, "new-wording", final=True)
    b.save(
        archive,
        {"training": r, "permutations": encode(arm, engine, data), "test": test, "extra": extra},
    )


def transfer(extra, r):
    p = fresh()
    ports = trainer.expected_ports()
    trainer.verify_stage(extra, p, ports, r["meta"], True)
    if extra["external"] != r["stages"][-1]["external"]:
        raise ValueError("unmatched controls")
    values = {}
    for task in d.TASKS:
        left, right = (
            [
                hit
                for q, hit in zip(rows, b.flags(rows, extra["answers"][label]), strict=True)
                if q.task == task
            ]
            for label, rows in p.items()
        )
        both = [a and z for a, z in zip(left, right, strict=True)]
        values[task] = (
            sum(left),
            sum(right),
            sum(both),
            sum(all(both[i : i + 4]) for i in range(0, len(both), 4)),
        )
    return values


def report(record, data):
    r = record["training"]
    arm = r["arm"]
    check_tokens(arm, record["permutations"], trainer.expected_ports())
    out = trainer.report(r, data, setup=settings, material=partial(material, arm))
    both = d.report(record["test"], r)
    surprise = transfer(record["extra"], r)
    for task, values in surprise.items():
        print(arm, "new wording", task, *values)
    print("extra costs", *[record["extra"][k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")])
    return {k: d.summary(v) for k, v in both.items()}, surprise, out[24]


def effect(a, s, e):
    return {
        "reuse": all(s[0][k][6] >= 48 and s[0][k][0] >= a[0][k][0] - 10 for k in d.TASKS[:2]),
        "transfer": s[0]["identifier"][6] >= 24,
        "additional": e[0]["identifier"][6] - s[0]["identifier"][6] >= 24,
        "new": all(s[1][k][2] >= 48 and s[1][k][2] - a[1][k][2] >= 24 for k in d.TASKS[:2]),
    }


def compare(folder, data, seed):
    values = []
    base = None
    for arm in ARMS:
        run = b.read(folder / f"variation-{arm}-{seed}.json.gz")
        rec = run["training"]
        if rec["arm"] != arm or rec["seed"] != seed:
            raise ValueError("unmatched conditions")
        if arm == "all":
            base = rec
            if (
                rec != b.read(folder / f"all-{seed}.json.gz")
                or run["test"]["probe"]["answers"]
                != b.read(folder / f"wording-all-{seed}.json.gz")["probe"]["answers"]
            ):
                raise ValueError("changed reference")
        if rec["meta"]["engine_sha256"] != base["meta"]["engine_sha256"] or any(
            x[k] != y[k]
            for x, y in zip(rec["curve"], base["curve"], strict=True)
            for k in ("phase", "update", "transitions", "targets")
        ):
            raise ValueError("different engine, schedule or token budget")
        values.append(report(run, data))
    print("criteria", effect(*values))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=trainer.SEED)
    cli.add_argument("--arm", choices=ARMS, default="all")
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--binary", type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--train", type=Path)
    group.add_argument("--evaluate", type=Path)
    args = cli.parse_args()
    root = args.train or args.evaluate
    if root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        if args.train:
            train(root, args.binary, args.arm, args.seed, args.data)
        collect(
            args.archive, root, args.binary, args.arm, args.seed, args.data, baseline=args.baseline
        )
    if args.archive.is_dir():
        compare(args.archive, args.data, args.seed)
    else:
        report(b.read(args.archive), args.data)
