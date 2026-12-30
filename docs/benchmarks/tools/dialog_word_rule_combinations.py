"""Separate unfamiliar German instructions from unfamiliar content on one direct graph."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import chain, product
from pathlib import Path

import dialog_word_rule_german as x

r, w, s, lex = x.r, x.w, x.s, x.lex
VERBS = ("Nenne", "Streiche", "Zeige", "Überspringe")
RANKS = ("erste", "zweite", "vordere", "hintere")
WORDS = ("Haus", "Baum", "Mond", "Wald", "Berg", "Zug")
ALPHABET = "".join(dict.fromkeys("?. " + " ".join((*WORDS, *VERBS, *RANKS, "das Wort"))))
MERGES = 128
EPOCHS = x.EPOCHS
SEEDS = range(16530, 16534)
PLANS = ("cycle", "bridge", "full")
ARMS = {f"{kind}-{plan}": (kind, plan) for plan, kind in product(PLANS, ("fast", "back4"))}
GROUPS = ("common", "bridge", "test")


@dataclass(frozen=True)
class Item:
    prompt: str
    answer: str
    limit: int = 2

    @property
    def key(self):
        return self.prompt


def item(words, v, k):
    a, b = words
    return Item(f"{VERBS[v]} das {RANKS[k]} Wort. {a} {b}?", words[(v + k) % 2] + ".")


def spell(pair):
    return tuple(WORDS[r.LETTERS.index(letter)] for letter in pair)


def contents(seed):
    return {
        label: [spell(a) for a in s.n.names(seed, pairs)]
        for label, pairs in (("train", r.BALANCED), ("novel", r.HELD))
    }


def group(seed, v, k):
    if (k - v) % 4 < 2:
        return "common"
    return "test" if v % 2 == seed % 2 else "bridge"


def instructions(seed, plan, index):
    # On a complete visit to the 24 word pairs, each verb is used twice.
    # A shift by two changes only the wording. All roles stay in the same slots.
    if plan not in PLANS:
        raise ValueError(plan)
    for v in range(4):
        varied = plan == "full" or (plan == "bridge" and v % 2 != seed % 2)
        shift = 2 if varied and index % 2 else 0
        for bit in (0, 1):
            yield v, (v + bit + shift) % 4


def batches(seed, plan, n=s.UPDATES, *, choose=instructions):
    if n <= 0 or n % 16:
        raise ValueError("use complete double passes")
    source = contents(seed)["train"] + [(word, word) for word in WORDS]
    seq = []
    for index in range(n // 8):
        turns = list(choose(seed, plan, index))
        for words in w.arrange(source, seed, f"words/pass/{index}"):
            seq.extend(item(words, *directive) for directive in turns)
    return [tuple(seq[i : i + 24]) for i in range(0, len(seq), 24)]


def vocabulary(training):
    # Two full passes contain all the individual words, including both verb families.
    subset = list(chain.from_iterable(training[:16]))
    code = lex.Code(ALPHABET, MERGES, subset)
    if len(subset) != 384 or any(
        len(code.encode(word)) != 1 for word in (*WORDS, *VERBS, *RANKS, "das", "Wort")
    ):
        raise ValueError("expected one neural input per individual word")
    return code, "".join(f"{i}\n" for i in range(384))


def settings(seed, spec):
    kind, plan = spec
    if plan not in PLANS:
        raise ValueError(plan)
    args = x.settings(seed, (kind, "single"))
    args[2] = str(MERGES)
    args[args.index("--alphabet") + 1] = ALPHABET
    return args


def contexts(seed):
    by = contents(seed)
    for label, values in by.items():
        for pair in values:
            for v, k in product(range(4), repeat=2):
                yield label, pair, group(seed, v, k), v, k, item(pair, v, k)


def panel(seed):
    return [q for *_, q in contexts(seed)]


def one(root, binary, name, seed, spec, training, design):
    code, chosen = vocabulary(training)
    target = root / name / str(seed)
    args = design(seed, spec)
    run = w.execute(target, binary, training, EPOCHS, args, lexicon=chosen)
    questions = panel(seed)
    ports = lex.inventory(binary, target, ALPHABET, MERGES, [a.prompt for a in questions], code)
    obs = []
    for i in range(1, EPOCHS + 1):
        m, stats = w.freeze(binary, target, i)
        obs.append(dict(**lex.predict(binary, m, questions, code, x.WAIT), freeze=stats))
    if obs[-1]["sha256"] != run["final"]:
        raise ValueError("different final weights")
    return dict(seed=seed, arm=name, observations=obs, **ports, **run)


def train(root, binary, jobs, resume=False):
    return x.train_cached(
        root, binary, jobs, ARMS, SEEDS, settings, batches, resume, encode=vocabulary, execute=one
    )


def score(seed, outputs):
    counts = Counter()
    pairs = {}
    for label, pair, kind, v, k, q in contexts(seed):
        answer = outputs[q.prompt]
        good = q.answer == answer
        counts[label, kind, "correct"] += good
        counts[label, kind, "opposite"] += answer == pair[1 - (v + k) % 2] + "."
        pairs.setdefault((label, pair), {}).setdefault(kind, []).append(good)
    for (label, pair), groups in pairs.items():
        complete = {k: all(groups[k]) for k in GROUPS}
        for k in GROUPS:
            counts[label, k, "full"] += complete[k]
        counts[label, "all"] += all(complete.values())
        counts[label, "ready"] += complete["common"] and complete["bridge"]
        if complete["common"] and complete["bridge"]:
            counts[label, "after-practice", sum(groups["test"])] += 1
        if (label, pair[::-1]) not in pairs:
            raise ValueError("missing reversal")
        if pair[0] < pair[1]:
            counts[label, "reversal"] += all(complete.values()) and all(
                all(z) for z in pairs[label, pair[::-1]].values()
            )
    return counts


def verify(data):
    engine = data["engine"]
    out = {}
    same = None
    for (seed, name), v in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        if (seed, name) != (v["seed"], v["arm"]):
            raise ValueError("wrong order of graphs")
        spec = ARMS[name]
        training = batches(seed, spec[1])
        code, selection = vocabulary(training)
        code.audit(v, training, EPOCHS, settings(seed, spec), selection)
        identity = (code.vocab, v["counts"], v["curve"][-1]["transitions"])
        if same is not None and same != identity:
            raise ValueError("different port frequencies, duration, or vocabulary")
        same = identity
        practice = {q.prompt for q in chain.from_iterable(training)}
        for label, _, kind, _, _, q in contexts(seed):
            exposed = label == "train" and GROUPS.index(kind) <= PLANS.index(spec[1])
            if (q.prompt in practice) != exposed or len(code.encode(q.prompt)) != 13:
                raise ValueError("wrong prompt split or duration")
        qs = panel(seed)
        for i, obs in enumerate(v["observations"], 1):
            results = lex.decode(obs, code, qs, engine, x.WAIT)
            out[seed, name, i] = score(seed, results)
    return out


def evaluate(by):
    def total(arm, group):
        return [by[seed, arm, EPOCHS]["novel", group, "full"] for seed in SEEDS]

    missing = total("fast-bridge", "test")
    baseline = total("fast-cycle", "test")
    gain = sum(missing) - sum(baseline)
    wins = sum(a > b for a, b in zip(missing, baseline, strict=True))
    common = sum(total("fast-bridge", "common"))
    complete = sum(total("fast-full", "test"))
    return gain, wins, common, complete, gain >= 12 and wins >= 3 and min(common, complete) >= 36


def describe(data):
    by = verify(data)
    print(
        "arm epoch content common /8 bridge /4 test /4 (answers, opposite, full per group) | ready all reversal"
    )
    for name in ARMS:
        for i in range(1, EPOCHS + 1):
            counts = sum((by[seed, name, i] for seed in SEEDS), Counter())
            for label in ("train", "novel"):
                print(
                    name,
                    i,
                    label,
                    *(
                        counts[label, k, stat]
                        for k in GROUPS
                        for stat in ("correct", "opposite", "full")
                    ),
                    *(counts[label, k] for k in ("ready", "all", "reversal")),
                )
        for label in ("train", "novel"):
            print("ready", name, label, *(counts[label, "after-practice", k] for k in range(5)))
        for seed in SEEDS:
            c = by[seed, name, EPOCHS]
            print(
                "graph",
                name,
                seed,
                *(c["novel", k] for k in ("ready", "all", "reversal")),
                c["novel", "test", "correct"],
            )
    print("primary", *evaluate(by))
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--resume-grid", action="store_true")
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs, v.resume_grid))
    describe(r.read(v.archive))
