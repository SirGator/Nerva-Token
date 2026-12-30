"""Transfer input, core and output cell groups, then freely generate the whole expression."""

import argparse
import base64
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_identifier_compound_prefix as h

x, ref, engines = h.x, h.ref, h.engines
OPTIONS = ["--device", "0", "transfer-dialog"]
PREFIXES = ("clarify", "clouds")
WHEN = ("start", "operation", "end")
GROUPS = ("input", "internal", "output", "rest")


def split(text, stage):
    if stage == "start":
        return "", text
    if stage == "operation":
        position = text.index(x.d.HEADER)
        return text[:position], text[position:]
    if stage == "end":
        return text, ""
    raise ValueError(stage)


def payload(panel):
    for other, stage in product(PREFIXES, WHEN):
        for q in panel:
            first, tail = split(q.prompt, stage)
            parts = (h.PREFIXES["blank"] + first, h.PREFIXES[other] + first, tail)
            yield "\t".join(s.encode().hex() for s in parts) + "\t0\n"


def capture(model, root, binary):
    checkpoint = root / (x.base.jobs.recipe_stem(x.recipe("mix")) + ".nvt")
    digest = engines.digest(checkpoint)
    if digest != model["meta"]["sha256"] or model["arm"] != "mix":
        raise ValueError("the original graph is required")
    command = [binary, *OPTIONS, checkpoint, "--generate", "32"]
    data = h.paths.replay(
        command, "".join(payload(ref.items())), lambda f: f.read().encode("ascii")
    )
    return dict(
        data, model=digest, engine=engines.digest(binary), options=OPTIONS + ["--generate", "32"]
    )


def follows(labels):
    """Count only distinct outcomes that are exactly determined by a bit on the entire cube."""
    if len(labels) != 16:
        raise ValueError("all combinations of the four state groups are required")
    if labels[0] == labels[15]:
        return "stable" if len(set(labels)) == 1 else "disrupted"
    for j, key in enumerate(GROUPS):
        if all(v == labels[15 if i & (1 << j) else 0] for i, v in enumerate(labels)):
            return key
    return "mixed"


def cube(rows, q):
    counts = Counter()
    flags = []
    for i, v in enumerate(rows):
        flags.append(x.p.grade(q, v)["correct"])
        counts["hits", i] += flags[-1]
    ids = [tuple(v["ids"]) for v in rows]
    counts["tokens", follows(ids)] += 1
    counts["accuracy", follows(flags)] += 1
    counts["lost"] += flags[0] and not flags[-1]
    counts["gained"] += flags[-1] and not flags[0]
    return counts


def matrices(data, prior, panel):
    previous = dict(h.parse(prior, panel))
    codes = prior["vocab"]["codes"][len(h.PREFIXES) :]
    lines = iter(base64.b64decode(data["records"], validate=True).decode("ascii").splitlines())
    for name, stage in product(PREFIXES, WHEN):
        left = previous["blank", "intact", 24]
        right = previous[name, "intact", 24]
        for q, c, a, b in zip(panel, codes, left, right, strict=True):
            rows = []
            for mask in range(16):
                time, tag, answer = next(lines).split("\t", 2)
                n = 24 + len(c) + 1
                if int(time) != 2 * n or int(tag) != mask:
                    raise ValueError("unaligned transfer")
                rows.append(h.reply(q, answer, n, prior["vocab"]["ports"]))
            if a["ids"] != rows[0]["ids"] or b["ids"] != rows[-1]["ids"]:
                raise ValueError("free generation on the intact branches changed")
            yield name, stage, q, rows
    if next(lines, None) is not None:
        raise ValueError("unexpected additional transfer")


def describe(model, prior, data):
    if (
        model["arm"] != "mix"
        or data["model"] != prior["model"]
        or data["model"] != model["meta"]["sha256"]
        or prior["engine"] != model["meta"]["engine_sha256"]
        or data["options"] != OPTIONS + ["--generate", "32"]
        or data["inputs"] != x.p.sha("".join(payload(ref.items())))
        or len(bytes.fromhex(data["engine"])) != 32
        or min(data["costs"][k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
    ):
        raise ValueError("wrong graph or intervention setup")
    scores = {k: Counter() for k in product(PREFIXES, WHEN)}
    for name, stage, q, rows in matrices(data, prior, ref.items()):
        scores[name, stage].update(cube(rows, q))
    print("prefix time; all 16 hit totals then lost gained")
    for (name, stage), counts in scores.items():
        print(
            name, stage, *(counts["hits", i] for i in range(16)), counts["lost"], counts["gained"]
        )
    print("endpoint different: input core output rest mixed | endpoint same: stable disrupted")
    for k in ("tokens", "accuracy"):
        for (name, stage), counts in scores.items():
            print(
                k,
                name,
                stage,
                *(counts[k, key] for key in (*GROUPS, "mixed", "stable", "disrupted")),
            )
    print("costs", data["costs"])
    return scores


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mix", type=Path)
    cli.add_argument("earlier", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    model = x.r.read(args.mix)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a new archive")
        x.r.write(args.archive, capture(model, args.root, args.binary))
    describe(model, x.r.read(args.earlier), x.r.read(args.archive))
