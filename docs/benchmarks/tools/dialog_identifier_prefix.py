"""Shape the first two outputs using the same German instructions and answers."""

import argparse
from collections import Counter
from pathlib import Path

import dialog_identifier_spacing as g

B, r, base, lex, p = g.B, g.r, g.base, g.lex, g.p
ARMS = ("staged", "mixed", "simultaneous", "reverse", "interval", "review", "warm", "two", "full")
PANEL = 512


def levels(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return {"full": ("*",), "two": ("2", "*")}.get(arm, ("1", "2", "*"))


def corpus(arm="staged"):
    return base.corpus("pair") * len(levels(arm))


def lengths(arm="staged"):
    # Prompts, merge training rows and answers stay byte identical. The
    # shortest response already contains a name, an operation and a number.
    return "".join((c + "\n") * B for c in levels(arm))


def lessons(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in g.ARMS:
        return g.lessons(arm)
    plan = {"warm": "000111" + "2" * 12, "two": "0" * 12 + "1" * 6, "full": "0" * 18}[arm]
    return [[(int(i) * B, (int(i) + 1) * B)] for i in plan]


def budget(arm):
    reps = Counter()
    for epoch in lessons(arm):
        for a, b in epoch:
            if a // B != (b - 1) // B:
                raise ValueError("mixed target block")
            reps[levels(arm)[a // B]] += b - a
    if sum(reps.values()) != 18 * B or any(n % B for n in reps.values()):
        raise ValueError("incomplete passes")
    transitions, full = lex.COUNTS["pair"]
    targets = reps["1"] + 2 * reps["2"] + full * (reps["*"] // B)
    return 18 * (transitions - full) + targets, targets


def recipe(seed, ticks, wait, output_wait=0):
    plan = g.e.recipe(seed, ticks, wait) + ["--target-prefix", "lens"]
    if output_wait:
        plan += ["--output-wait", output_wait]
    return plan


def physical_ticks(arm, ticks, wait, output_wait):
    transitions, targets = budget(arm)
    first = B * 18
    return ticks * transitions + wait * first + output_wait * (targets - first)


def inventory_budget(arm):
    transitions, full = lex.COUNTS["pair"]
    targets = sum(full if level == "*" else int(level) * B for level in levels(arm))
    return (transitions - full) * len(levels(arm)) + targets, targets


def prepare(root, binary, arm):
    size = len(levels(arm)) * B
    stages = base.audit.lesson_text(lessons(arm), size)
    root.mkdir(exist_ok=False, parents=True)
    (root / "train.tsv").write_text(corpus(arm), encoding="utf-8")
    (root / "words.txt").write_text(lex.selection(), encoding="ascii")
    (root / "stages").write_text(stages, encoding="ascii")
    (root / "lens").write_text(lengths(arm), encoding="ascii")
    ports, _ = lex.coverage.read(
        binary, root / "train.tsv", 256, [], lexicon="words.txt", target_prefix="lens"
    )
    digest = p.sha("".join(f"{i}\t{r.text.hex()}\n" for i, r in enumerate(ports)))
    counts = (sum(r.prompt + r.answer for r in ports) - size, sum(r.answer for r in ports))
    if (
        digest != lex.PORTS
        or ports[0].prompt != size
        or ports[1].answer != B
        or counts != inventory_budget(arm)
    ):
        raise ValueError("unexpected ports, counts or boundaries")


def cases():
    return [q for q in base.task.samples("pair") if len(q.name) == 2] + list(base.task.panel())


def fit(args):
    prepare(args.train, args.binary, args.arm)
    path = base.jobs.train(
        args.train,
        recipe(args.seed, args.ticks, args.response_wait, getattr(args, "output_wait", 0)),
        binary=args.binary,
        device=args.device,
        checkpoint_every=6,
    )
    out = g.capture(args, path, study="prefix", probes=cases())
    if getattr(args, "output_wait", 0):
        out["prefix"]["output_wait"] = args.output_wait
    return out


def stats(qs, rows, *, paired):
    out = Counter()
    prev = None
    for i, (q, row) in enumerate(zip(qs, rows, strict=True)):
        grade = p.grade(q, row)
        out += grade
        # A partial string is not a valid expression. Count it *also*
        # as an unforced prefix even when the network does not stop.
        s = row["text"]
        prefix = s.startswith(q.name)
        out["first"] += s.startswith(q.name[0])
        out["prefix"] += prefix
        out["second"] += s[1:2] == q.name[1]
        out["repeat"] += s[:2] == q.name[0] * 2
        if paired and i % 2:
            a, u, v = prev
            if (a.name, a.op, a.n) != (q.name[::-1], q.op, q.n):
                raise ValueError("unmatched order pair")
            out["both_prefix"] += u and prefix
            out["both"] += v and grade["correct"]
        prev = q, prefix, grade["correct"]
    if paired and len(qs) % 2:
        raise ValueError("missing reverse")
    return out


def verify(result):
    block = result["prefix"]
    arm = block["arm"]
    m, c = block["metadata"], block["curve"][-1]
    wait = block["wait"]
    options = ["--device", str(m["device"]), "batch"] + (
        ["--response-wait", str(wait)] if wait else []
    )
    output_wait = block.get("output_wait", 0)
    if output_wait:
        options += ["--output-wait", str(output_wait)]
    if (
        result["options"] != options
        or m["lexicon_sha256"] != p.sha(lex.selection())
        or m["target_prefix_sha256"] != p.sha(lengths(arm))
        or m["sha256"] != result["sha256"]
        or m["engine_sha256"] != result["engine_sha256"]
        or block["ports"] != lex.PORTS
        or m["settings"] != list(map(str, recipe(block["seed"], block["ticks"], wait, output_wait)))
        or (int(c["transitions"]), int(c["targets"])) != budget(arm)
        or m["checkpoint_every"] != 6
    ):
        raise ValueError("unexpected settings, costs or ports")
    pairs = [tuple(s.split("\t")) for s in corpus(arm).splitlines()]
    base.audit.inspect_run(m, block["curve"], [], pairs, [], "practice", lessons=lessons(arm))
    take = {}
    qs = cases()
    for epoch, obs in zip(g.OBS, block["trajectory"], strict=True):
        if (
            any(obs[k] != result[k] for k in ("engine_sha256", "options"))
            or min(obs[k] for k in ("peak_rss_kib", "elapsed_s", "cpu_s")) <= 0
        ):
            raise ValueError("inconsistent observation")
        rows = obs["records"]
        if epoch == 18 and (
            obs["sha256"] != result["sha256"] or rows[-PANEL:] != result["records"][-PANEL:]
        ):
            raise ValueError("final replay changed")
        take[epoch] = (
            stats(qs[:-PANEL], rows[:-PANEL], paired=False),
            stats(qs[-PANEL:], rows[-PANEL:], paired=True),
        )
    return take


FIELDS = [
    "total",
    "first",
    "second",
    "prefix",
    "both_prefix",
    "repeat",
    "parsed",
    "name",
    "op",
    "number",
    "correct",
    "both",
]


def score(result):
    take = verify(result)
    block = result["prefix"]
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
    if "output_wait" in block:
        o = block["output_wait"]
        print(
            "output-wait",
            o,
            "ticks",
            physical_ticks(block["arm"], block["ticks"], block["wait"], o),
        )
    print("epoch group", *FIELDS)
    for epoch, (seen, new) in take.items():
        for label, s in (("train", seen), ("new", new)):
            print(epoch, label, *(s[k] for k in FIELDS))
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
    cli.add_argument("--output-wait", type=int, choices=range(6), default=0)
    cli.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    cli.set_defaults(plain=False)
    args = cli.parse_args()
    if args.train:
        if not args.arm or args.archive.exists():
            cli.error("specify --arm and a fresh destination")
        r.write(args.archive, fit(args))
    score(r.read(args.archive))
