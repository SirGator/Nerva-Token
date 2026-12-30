"""Separate name punctuation from a perfectly correlated cue on direct input ports."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dialog_identifier_compound_stream_check as s

x, h, r = s.x, s.h, s.r
CUES = {
    "original": "Die Variable heißt ",
    "swiss": "Die Variable heisst ",
    "now": "Die Variable ist nun ",
    "speaker": "Ich nenne die Variable ",
    "space": "Die Variable hei t ",
}
PARTS = ("underscore", "digit")
BASE = CUES["original"]
BLOCK = 768


def condition(q, cue, style):
    if q.prompt.count(BASE) != 1 or q.name.count("_") != 1 or style not in PARTS:
        raise ValueError("need a late compound question")
    sep = "_" if style == "underscore" else ("3" if q.n == 2 else "2")
    name = q.name.replace("_", sep)
    text = q.prompt.replace(BASE, CUES[cue]).replace(q.name, name)
    return replace(q, key=f"{cue}-{style}-{q.key}", prompt=text, name=name)


def cases():
    questions = x.cases()[:BLOCK]
    return [condition(q, cue, k) for cue, k in product(CUES, PARTS) for q in questions]


def inventories(binary, root, panel):
    pairs = [line.split("\t") for line in x.corpus("mix").splitlines()]
    words = list(
        dict.fromkeys(
            [
                *CUES.values(),
                "ß",
                "_",
                "2",
                "3",
                *(q.prompt for q in panel),
                *(s for row in pairs for s in row),
            ]
        )
    )
    ports, ids = x.lex.coverage.read(binary, root / "train.tsv", 256, words, lexicon="words.txt")
    if [v.text.hex() for v in ports] != s.vocabulary():
        raise ValueError("unexpected vocabulary")
    freq = Counter()
    for question, answer in pairs:
        freq[ids[question].count(326), ids[question].count(97), ids[answer].count(97)] += 1
    return {
        "codes": {k: ids[v] for k, v in CUES.items()},
        "inputs": [ids[q.prompt] for q in panel],
        "counts": [v.prompt for v in ports],
        "hist": sorted([*k, n] for k, n in freq.items()),
    }


def check_inputs(v, panel):
    ports = s.vocabulary()

    def raw(seq):
        if not seq or any(j < 2 or j >= len(ports) for j in seq):
            raise ValueError("bad input port")
        return bytes.fromhex("".join(ports[j] for j in seq))

    if (
        v["hist"] != [[0, 0, 0, 10752], [1, 1, 1, 5376]]
        or len(v["counts"]) != 514
        or v["counts"][326] != 5376
        or v["counts"][97] != 5376
        or len(v["inputs"]) != len(panel)
        or len(panel) != BLOCK * len(CUES) * 2
    ):
        raise ValueError("unmatched training correlation or panel")
    codes = v["codes"]
    for key, text in CUES.items():
        ids = codes[key]
        if (
            len(ids) != 15
            or raw(ids) != text.encode()
            or any(v["counts"][j] <= 0 for j in ids)
            or ids.count(326) != int(key == "original")
        ):
            raise ValueError("unmatched cue")

    def changed(a, b):
        return [i for i, (l, r) in enumerate(zip(a, b, strict=True)) if l != r]

    if changed(codes["original"], codes["space"]) != [12] or changed(
        codes["original"], codes["swiss"]
    ) != [12, 13]:
        raise ValueError("wrong orthographic control")
    for j, (q, ids) in enumerate(zip(panel, v["inputs"], strict=True)):
        label = j // BLOCK
        cue = list(CUES)[label // 2]
        dot = int(q.prompt.endswith("."))
        head = len(ids) - 18 - dot
        sep = head + 16
        if (
            head < 0
            or ids[head : head + 15] != codes[cue]
            or raw(ids) != q.prompt.encode()
            or raw(ids[head + 15 : head + 18]) != q.name.encode()
            or ids[sep] != (97 if label % 2 == 0 else (53 if q.n == 2 else 52))
        ):
            raise ValueError("changed name, prompt or cue boundary")
        base = v["inputs"][j % BLOCK]
        if (
            ids[:head] != base[:head]
            or ids[head + 15 : sep] != base[head + 15 : sep]
            or ids[sep + 1 :] != base[sep + 1 :]
        ):
            raise ValueError("different stimulus outside cue and separator")


def capture(directory, root, binary):
    out = {}
    panel = cases()
    for arm in s.ARMS:
        model = r.read(s.b.file(directory, arm))
        x.verify(model)
        work = root / f"compound-{arm}-{x.SEED}"
        path = work / (x.base.jobs.recipe_stem(x.recipe(arm)) + ".nvt")
        meta = model["meta"]
        for file, key in (
            (path, "sha256"),
            (binary, "engine_sha256"),
            (work / "train.tsv", "training_sha256"),
            (work / "words.txt", "lexicon_sha256"),
        ):
            if h.engines.digest(file) != meta[key]:
                raise ValueError("incorrect model, program or training data")
        if "inventory" not in out:
            out["inventory"] = inventories(binary, work, panel)
            check_inputs(out["inventory"], panel)
        args = SimpleNamespace(
            binary=binary, label="cue-" + arm, checkpoint=path, plain=False, device=0
        )
        out[arm] = h.engines.direct(args, panel)
    return out


def score(panel, rows):
    # The digit control has no underscore, so no left/right split is defined.
    counts = Counter()
    hits = []
    for q, row in zip(panel, rows, strict=True):
        grade = x.p.grade(q, row)
        hits.append(bool(grade["correct"]))
        counts.update(grade)
    return counts, hits


def describe(directory, data):
    panel = cases()
    check_inputs(data["inventory"], panel)
    print("model cue separator | contains-underscore valid correct name op number strict-reversals")
    thresholds = []
    for arm in s.ARMS:
        model = r.read(s.b.file(directory, arm))
        x.verify(model)
        rows = s.verify_eval(model["meta"], data[arm], 1)
        if len(rows) != len(panel) or any(
            row["prompt_tokens"] != len(ids) + 1
            for row, ids in zip(rows, data["inventory"]["inputs"], strict=True)
        ):
            raise ValueError("incomplete or mistimed generation")
        baseline = model["final"]["records"][:BLOCK]
        if rows[:BLOCK] != [
            dict(v, key=q.key) for v, q in zip(baseline, panel[:BLOCK], strict=True)
        ]:
            raise ValueError("independent baseline changed")
        output = {}
        for j, (cue, style) in enumerate(product(CUES, PARTS)):
            sl = slice(j * BLOCK, (j + 1) * BLOCK)
            counts, hits = score(panel[sl], rows[sl])
            flags = [97 in v["ids"] for v in rows[sl]]
            output[cue, style] = flags
            paired = sum(a and b for a, b in zip(hits[::2], hits[1::2], strict=True))
            print(
                arm,
                cue,
                style,
                sum(flags),
                *(counts[k] for k in ("parsed", "correct", "name", "op", "number")),
                paired,
            )
        for key in ("swiss", "space", "now", "speaker"):
            for style in PARTS:
                left = output["original", style]
                right = output[key, style]
                lost = sum(a and not b for a, b in zip(left, right, strict=True))
                gain = sum(b and not a for a, b in zip(left, right, strict=True))
                print("orthography", arm, key, style, lost, gain, lost - gain)
                if style == "underscore" and key in ("swiss", "space"):
                    thresholds.append(lost - gain >= 192)
        for key in CUES:
            print("separator", arm, key, sum(output[key, "underscore"]) - sum(output[key, "digit"]))
        print("cost", arm, *(data[arm][k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")))
    print("decision", thresholds, all(thresholds))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parents[1] / "dialog-lexicon"
    )
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh archive")
        r.write(args.archive, capture(args.data, args.root, args.binary))
    describe(args.data, r.read(args.archive))
