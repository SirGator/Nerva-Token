"""Learn from instructions with an explicit second exposure to the same name."""

import argparse
from dataclasses import replace
from pathlib import Path

import dialog_identifier_prefix as pref

g, base, lex, p, r, B = pref.g, pref.base, pref.lex, pref.p, pref.r, pref.B
SIDES = ("after", "before")
ORDERS = ("early", "late", "mix", "together")
ARMS = tuple(f"{k}-{s}" for s in SIDES for k in ORDERS)


def augment(q, side):
    cue = f"Variable: {q.name}."
    assert side in SIDES
    parts = (cue, q.prompt) if side == "before" else (q.prompt, cue)
    return replace(q, prompt=" ".join(parts), key=side + "-" + q.key)


def corpus(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    side = arm.split("-")[-1]
    # The repeated name is present in the *training text*. Neither the
    # runtime nor the tokenizer extracts identifiers from a question.
    rows = [augment(q, side) for q in base.task.samples("pair")]
    if len(rows) != B or not {q.name for q in rows}.isdisjoint(q.name for q in base.task.panel()):
        raise ValueError("unexpected names")
    return base.corpus("pair") + "".join(f"{q.prompt}\t{q.answer}\n" for q in rows)


def lessons(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    plan = arm.split("-")[0]
    if plan == "together":
        h = B // 3
        return [
            [
                (k * h + (B if k == epoch % 3 else 0), (k + 1) * h + (B if k == epoch % 3 else 0))
                for k in range(3)
            ]
            for epoch in range(18)
        ]
    labels = {"early": "1" * 6 + "0" * 12, "late": "0" * 12 + "1" * 6, "mix": "100" * 6}
    return [[(int(i) * B, (int(i) + 1) * B)] for i in labels[plan]]


def cases():
    ordinary = list(base.task.panel())
    return ordinary + [augment(q, s) for s in SIDES for q in ordinary]


def prepare(root, binary, arm):
    root.mkdir(exist_ok=False, parents=True)
    (root / "train.tsv").write_text(corpus(arm), encoding="utf-8")
    (root / "words.txt").write_text(lex.selection(), encoding="ascii")
    (root / "stages").write_text(base.audit.lesson_text(lessons(arm), 2 * B), encoding="ascii")
    ports, _ = lex.coverage.read(binary, root / "train.tsv", 256, [], lexicon="words.txt")
    digest = p.sha("".join(f"{i}\t{r.text.hex()}\n" for i, r in enumerate(ports)))
    counts = (sum(r.prompt + r.answer for r in ports) - 2 * B, sum(r.answer for r in ports))
    if digest != lex.PORTS or counts[1] != lex.COUNTS["pair"][1] * 2:
        raise ValueError("unexpected direct ports or targets")
    return counts


def fit(args):
    counts = prepare(args.train, args.binary, args.arm)
    path = base.jobs.train(
        args.train,
        g.e.recipe(args.seed, args.ticks, args.response_wait),
        binary=args.binary,
        device=args.device,
        checkpoint_every=6,
    )
    result = g.capture(args, path, study="echo", probes=cases())
    result["echo"]["counts"] = counts
    return result


def verify(result):
    block = result["echo"]
    arm = block["arm"]
    m, c = block["metadata"], block["curve"][-1]
    wait = block["wait"]
    options = ["--device", str(m["device"]), "batch"] + (
        ["--response-wait", str(wait)] if wait else []
    )
    full, targets = lex.COUNTS["pair"]
    steps = 736243
    if (
        result["options"] != options
        or block["counts"] != [steps, 2 * targets]
        or m["lexicon_sha256"] != p.sha(lex.selection())
        or m["sha256"] != result["sha256"]
        or m["engine_sha256"] != result["engine_sha256"]
        or block["ports"] != lex.PORTS
        or m["settings"] != list(map(str, g.e.recipe(block["seed"], block["ticks"], wait)))
        or (int(c["transitions"]), int(c["targets"])) != (6 * (steps + full), 18 * targets)
        or m["checkpoint_every"] != 6
    ):
        raise ValueError("unexpected settings, costs or ports")
    pairs = [tuple(s.split("\t")) for s in corpus(arm).splitlines()]
    base.audit.inspect_run(m, block["curve"], [], pairs, [], "practice", lessons=lessons(arm))
    take = {}
    qs = cases()
    n = pref.PANEL
    for epoch, obs in zip(g.OBS, block["trajectory"], strict=True):
        if (
            any(obs[k] != result[k] for k in ("engine_sha256", "options"))
            or min(obs[k] for k in ("peak_rss_kib", "elapsed_s", "cpu_s")) <= 0
        ):
            raise ValueError("inconsistent observation")
        rows = obs["records"]
        if len(rows) != len(qs) or (
            epoch == 18
            and (obs["sha256"] != result["sha256"] or rows[:n] != result["records"][-n:])
        ):
            raise ValueError("invalid or non-reproducible final observations")
        for i, k in enumerate(("original", *SIDES)):
            a = slice(i * n, (i + 1) * n)
            take[epoch, k] = pref.stats(qs[a], rows[a], paired=True)
    return take


def score(result):
    table = verify(result)
    block = result["echo"]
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
    print("epoch group", *pref.FIELDS)
    for (epoch, key), v in table.items():
        print(epoch, key, *(v[k] for k in pref.FIELDS))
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
