"""Factor the two effective stimulus changes in heißt/heisst at constant neural timing."""

import argparse
import base64
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import dialog_identifier_compound_cues as c

s, h, r, x = c.s, c.h, c.r, c.x
PAIRS = tuple(product(("ß", "s"), ("t", "st")))
IDS = {"ß": 326, "s": 117, "t": 118, "st": 282}
COUNT = 2 * c.BLOCK


def groups(old):
    groups = defaultdict(list)
    inputs = old["inventory"]["inputs"]
    for i, q in enumerate(c.cases()[:COUNT]):
        a, b = q.prompt.split(c.BASE)
        j = len(inputs[i]) - 6 - int(b.endswith("."))
        if inputs[i][j : j + 2] != [326, 118]:
            raise ValueError("unmatched last two ports")
        for first, end in PAIRS:
            key = a + "Die Variable hei" + first
            groups[key, j + 1].append((end + " " + b, i, first, end))
    return groups


def requests(g):
    return "".join(
        f"intact\t{prefix.encode().hex()}\t{n}\t{len(panel)}\n"
        + "".join(f"32\t{suffix.encode().hex()}\n" for suffix, *_ in panel)
        for (prefix, n), panel in g.items()
    )


def check_partition(g, old, codes):
    inputs = old["inventory"]["inputs"]
    for (prefix, n), panel in g.items():
        a = codes[prefix]
        if len(a) != n:
            raise ValueError("wrong prefix duration")
        for suffix, i, first, end in panel:
            seq = inputs[i]
            expected = seq[: n - 1] + [IDS[first], IDS[end]] + seq[n + 1 :]
            if a + codes[suffix] != expected:
                raise ValueError("unmatched cue combination")


def capture(root, binary, old):
    g = groups(old)
    words = sorted(set([v[0] for v in g] + [v[0] for group in g.values() for v in group]))
    out = {}
    for arm in s.ARMS:
        work = root / f"compound-{arm}-{x.SEED}"
        model = work / (x.base.jobs.recipe_stem(x.recipe(arm)) + ".nvt")
        if "codes" not in out:
            _, out["codes"] = x.lex.coverage.read(
                binary, work / "train.tsv", 256, words, lexicon="words.txt"
            )
            check_partition(g, old, out["codes"])
        engine, path = h.engines.digest(binary), h.engines.digest(model)
        if (engine, path) != (old[arm]["engine_sha256"], old[arm]["sha256"]):
            raise ValueError("unexpected binary or model")
        cmd = ["--device", "0", "history"]
        data = h.paths.replay(
            [binary, *cmd, model], requests(g), lambda lines: lines.read().encode("ascii")
        )
        out[arm] = dict(data, engine=engine, model=path, cmd=cmd)
    return out


def parse(old, arm, g, obs, codes):
    if (
        obs["model"] != old[arm]["sha256"]
        or obs["engine"] != old[arm]["engine_sha256"]
        or obs["cmd"] != ["--device", "0", "history"]
        or obs["inputs"] != x.p.sha(requests(g))
        or min(obs["costs"][k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
    ):
        raise ValueError("incorrect replay")
    lines = iter(base64.b64decode(obs["records"], validate=True).decode("ascii").splitlines())
    panel = c.cases()[:COUNT]
    by = {pair: [None] * COUNT for pair in PAIRS}
    for (_, n), cases in g.items():
        if list(map(int, next(lines).split("\t"))) != [n, 2 * n, len(cases)]:
            raise ValueError("wrong replay timing")
        for tail, i, a, b in cases:
            row = h.reply(panel[i], next(lines), len(codes[tail]) + 1, s.vocabulary())
            if (a, b) in (PAIRS[0], PAIRS[-1]):
                ref = old[arm]["records"][i + (COUNT if a == "s" else 0)]
                if row["ids"] != ref["ids"] or row["stop"] != ref["stop"]:
                    raise ValueError("unmodified endpoint changed")
            if by[a, b][i] is not None:
                raise ValueError("duplicate branch")
            by[a, b][i] = row
    if next(lines, None) is not None or any(None in rows for rows in by.values()):
        raise ValueError("wrong number of interventions")
    return by


def describe(old, data):
    c.check_inputs(old["inventory"], c.cases())
    g = groups(old)
    check_partition(g, old, data["codes"])
    for arm in s.ARMS:
        by = parse(old, arm, g, data[arm], data["codes"])
        masks = [
            "".join("1" if 97 in row["ids"] else "0" for row in group)
            for group in zip(*(by[pair] for pair in PAIRS), strict=True)
        ]
        print(
            arm,
            "paired",
            sorted(Counter(zip(masks[: c.BLOCK], masks[c.BLOCK :], strict=True)).items()),
        )
        panel = c.cases()
        for j, k in enumerate(c.PARTS):
            sl = slice(c.BLOCK * j, c.BLOCK * (j + 1))
            table = Counter(masks[sl])
            counts = [sum(n for label, n in table.items() if label[i] == "1") for i in range(4)]
            print(arm, k, "hits", *counts, "patterns", sorted(table.items()))
            print("full", *(c.score(panel[sl], by[pair][sl])[0]["correct"] for pair in PAIRS))
        print(arm, data[arm]["costs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dialog-lexicon/cues-16464.json.gz",
    )
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    prior = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a new archive")
        r.write(args.archive, capture(args.root, args.binary, prior))
    describe(prior, r.read(args.archive))
