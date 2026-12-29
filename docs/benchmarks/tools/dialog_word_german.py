"""German completions about untrained names. Class and consequence never share an output code."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_names as n
import dialog_word_steps as w

SYLLABLES = dict(zip("ABCDEF", ("ne", "li", "lu", "ko", "me", "ra"), strict=True))
NOUN = {"1": "Hund", "2": "Wolf"}
VERB = {"1": "bellt.", "2": "heult."}
# Full, unambiguous single character ports, including space and punctuation.
ALPHABET = "".join(
    dict.fromkeys(w.SYMBOLS + "NeliLukoMeraKoRaLime ist ein Hund. Wolf bellt.heult.:")
)
ARMS = {
    "german": ("sentence", "words", 1, 2, "XXUU"),
    "names": ("sentence", "letters", 1, 2, "XXUU"),
    "compact": ("compact", "words", 1, 2, "XXUU"),
    "terse": ("terse", "words", 1, 2, "XXUU"),
    "terse-letters": ("terse", "letters", 1, 2, "XXUU"),
    "two": ("sentence", "words", 2, 1, "XXUU"),
    "interleaved": ("sentence", "words", 1, 2, "mix"),
    "single": ("sentence", "words", 1, 2, "SSXU"),
}
EPOCHS = 8


def spelling(s, kind):
    if kind == "letters":
        return s
    if kind == "words":
        return "".join(SYLLABLES[t] for t in s).capitalize()
    raise ValueError(kind)


def phrase(name, i, fmt):
    if fmt == "sentence":
        return f"{name} ist ein {NOUN[i]}. "
    if fmt == "compact":
        return f"{name}: {NOUN[i]}. "
    if fmt == "terse":
        return f"{name}{NOUN[i][0]}."
    raise ValueError(fmt)


def group(a, z, fmt):
    return [
        w.Case(phrase(a, i, fmt) + phrase(z, j, fmt) + q + " ", VERB[k])
        for i, j in product("12", repeat=2)
        for q, k in ((a, i), (z, j))
    ]


def content(seed, arm):
    fmt, style, *_ = ARMS[arm]
    parts = {}
    for part, words in (("train", r.BALANCED), ("novel", r.HELD)):
        names = [spelling(a, style) for a in n.names(seed, words)]
        parts[part] = [group(a, z, fmt) for a, z in permutations(names, 2)]
        parts["single-" + part] = [
            [w.Case(phrase(a, i, fmt) + a + " ", VERB[i]) for i in "12"] for a in names
        ]
        if part == "novel":
            parts["absent"] = [[w.Case(a + " ", "......") for a in names]]
    return parts


def panel(items):
    return {
        "train": items["train"] + items["single-train"],
        "novel": items["novel"],
        "single-novel": items["single-novel"],
        "absent": items["absent"],
    }


def training(seed, arm, items):
    mode = ARMS[arm][-1]
    units = "XXUU" if mode == "mix" else mode
    groups = {
        "S": items["single-train"],
        "X": [g[2:6] for g in items["train"]],
        "U": items["train"],
    }
    seq = []
    for i, c in enumerate(units):
        label = "both" if c in "XU" and c not in units[:i] else f"bridge/{i}"
        seq += b.batches_for(groups[c], seed, label, 1224)
    return w.arrange(seq, seed, "full-duration") if mode == "mix" else seq


def settings(seed, arm):
    _, _, ticks, wait, _ = ARMS[arm]
    return w.recipe(seed, EPOCHS, core=32, degree=24, ticks=ticks, alphabet=ALPHABET) + [
        "--response-wait",
        str(wait),
    ]


def one(root, binary, arm, seed):
    items = content(seed, arm)
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        panel(items),
        training(seed, arm, items),
        settings(seed, arm),
        EPOCHS,
        ALPHABET,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(b.SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    return verify_study(data, ARMS, content, training, settings, lambda arm: VERB)


def verify_study(data, arms, make, schedule, options, targets, seeds=b.SEEDS):
    take = {}
    hashes = {}
    for (seed, arm), run in zip(product(seeds, arms), data["runs"], strict=True):
        groups = make(seed, arm)
        verbs = targets(arm)
        questions = panel(groups)
        seq = schedule(seed, arm, groups)
        stats = b.check_run(
            data, run, arm, seed, seq, options(seed, arm), EPOCHS, questions, ALPHABET
        )
        if arm in ("german", "interleaved"):
            assert hashes.setdefault(seed, Counter(seq)) == Counter(seq)
        for row, d in zip(stats, run["observations"], strict=True):
            y = w.decode(d, b.questions(questions), ALPHABET)
            for part, pairs in (("train", r.BALANCED), ("novel", r.HELD)):
                rows = groups[part]
                row[part] = b.diagnostics(rows, y)
                for block in rows:
                    firsts = [y[q.prompt][0] == q.answer[0] for q in block]
                    row[part]["all_first"] += all(firsts)
                    for q in block:
                        out = y[q.prompt]
                        row[part]["invalid"] += out not in verbs.values()
                        row[part]["hybrid"] += out in ("hellt.", "beult.")
                subsets = {}
                for block, (a, z) in zip(rows, permutations(n.names(seed, pairs), 2), strict=True):
                    subsets.setdefault(n.relation(a, z), []).append(block)
                for k, sub in subsets.items():
                    row[part + "-" + k] = b.diagnostics(sub, y)
            raw = [y[q.prompt] for q in chain.from_iterable(groups["absent"])]
            # A hidden category is ambiguous. The same completion counts once
            # against either possible continuation, including malformed output.
            count = sum(v == answer for v in raw for answer in verbs.values())
            assert count <= len(raw)
            row["absent"] = Counter(hits=count, total=2 * len(raw))
        take.setdefault(arm, []).append(stats)
    return take


def describe(data):
    print_metrics(verify(data), data)


def print_metrics(verified, data):
    if not verified:
        raise ValueError("empty study")
    print(
        "arm epoch known, novel correct/complete, reverse/same first/same last/different, single both, absent hits"
    )
    for mode, runs in verified.items():
        for i in (3, 5, 7):
            a, x, s, u = (
                b.aggregate(runs, part, i) for part in ("train", "novel", "single-novel", "absent")
            )
            print(
                mode,
                i + 1,
                a["complete"],
                x["exact"],
                x["complete"],
                *(
                    b.aggregate(runs, "novel-" + k, i)["complete"]
                    for k in ("reverse", "same-first", "same-last", "different")
                ),
                s["complete"],
                u["hits"],
            )
        print("generation", mode, x["first"], x["all_first"], x["invalid"], x["hybrid"])
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive))
