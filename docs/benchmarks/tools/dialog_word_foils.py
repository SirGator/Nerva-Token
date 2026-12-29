"""Repetition, similar foils, and novel names after learning from a single definition."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import chain, permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_zaluko_ports as p

t = p.t
h = p.h
z = p.z
w = p.w
SEEDS = range(16748, 16768)
ARMS = ("parts", "letters", "bare", "develop")
# Extra ports must remain ordinary candidates, even when never targets.
PAD = "".join(chr(0xE000 + i) for i in range(32))
STAGES = range(1, z.EPOCHS + 1)


def settings(seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    alphabet = z.ALPHABET + PAD if arm == "letters" else z.ALPHABET
    cfg = w.recipe(
        seed, z.EPOCHS, core=32, degree=24, ticks=1, plastic=arm == "develop", alphabet=alphabet
    )
    cfg += ["--response-wait", "2"]
    if arm != "letters":
        cfg[2] = "32"
        cfg += ["--lexicon", "vocab.txt"]
    return cfg


def lessons(seed, arm):
    seq = h.training(seed, "single")
    if arm in ("bare", "develop"):
        for j, batch in enumerate(seq):
            absent = [i for i, q in enumerate(batch) if q.answer == z.UNKNOWN]
            assert len(absent) == 8
            i = int(w.sha(f"bare/{seed}/{j}"), 16) % 8
            k = absent[i]
            target = batch[k]
            _, sep, name = target.prompt.partition(z.QUERY["value"])
            assert sep and name[-1] == "?"
            q = w.Case(sep + name, target.answer)
            seq[j] = batch[:k] + (q,) + batch[k + 1 :]
    return seq


def prepare(seed, arm):
    seq = lessons(seed, arm)
    settings_ = settings(seed, arm)
    forms = p.source(seed, "single")
    alphabet = settings_[settings_.index("--alphabet") + 1]
    merges = int(settings_[2])
    code = t.Code(alphabet, merges, forms)
    if len(code.vocab) != 68:
        raise ValueError("the arms must have the same number of ports")
    indices = t.selection(seq, forms) if merges else None
    return seq, settings_, code, indices


def names(seed):
    train = set(z.names(seed, z.TRAIN))
    reference = z.names(seed, z.NEW)
    all_words = ("".join(letters).capitalize() for letters in permutations(z.SYLLABLES, 3))
    return reference + [x for x in all_words if x not in train and x not in reference]


@lru_cache(maxsize=3)
def panel(seed, final):
    words = names(seed) if final else z.names(seed, z.NEW)
    return (
        [h.hint(a, c, i) for a, i, c in product(words, z.CATEGORY, words)]
        + [w.Case(z.ask("value", a), z.UNKNOWN) for a in words]
        + [w.Case(z.ask("value", i), v) for i, v in z.CATEGORY.items()]
    )


def one(root, binary, arm, seed):
    path = root / arm / str(seed)
    seq, opts, code, indices = prepare(seed, arm)
    row = w.execute(path, binary, seq, z.EPOCHS, opts, lexicon=indices)
    alphabet = opts[opts.index("--alphabet") + 1]
    info = t.inventory(
        binary, path, alphabet, int(opts[2]), names(seed) + z.names(seed, z.TRAIN), code
    )
    obs = []
    for epoch in STAGES:
        file, cost = w.freeze(binary, path, epoch)
        qs = panel(seed, epoch == z.EPOCHS)
        obs.append(dict(**t.predict(binary, file, qs, code, 2), freeze=cost))
    run = dict(arm=arm, seed=seed, **row, **info, observations=obs)
    code.audit(run, seq, z.EPOCHS, opts, indices)
    r.write(path / "measurements.json.gz", run)
    return run


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def distance(a, c):
    return tuple(i // 2 for i in (0, 2, 4) if a[i : i + 2] != c[i : i + 2])


def evaluate(anchors, words, y):
    # All questions are fixed before the corresponding model responses are read.
    row = Counter()
    for a in anchors:
        bare = y[z.ask("value", a)]
        row["bare"] += bare == z.UNKNOWN
        row["n"] += 1
        complete = True
        both = True
        for animal, v in z.CATEGORY.items():
            same = y[h.hint(a, a, animal).prompt] == v
            row["matched"] += same
            both &= same
            this = same
            for c in words:
                if c == a:
                    continue
                q = h.hint(a, c, animal)
                rejected = y[q.prompt] == z.UNKNOWN
                row["missing"] += rejected
                row["missing_n"] += 1
                row["copied"] += y[q.prompt] == v
                this &= rejected
                delta = distance(a, c)
                k = f"near{delta[0] + 1}" if len(delta) == 1 else f"far{len(delta)}"
                row[k] += rejected
                row[k + "-n"] += 1
            row["specific"] += this
            complete &= this
        row["both"] += both
        row["complete"] += complete
        row["joint"] += complete and bare == z.UNKNOWN
    return row


def scores(run, engine, code):
    seed = run["seed"]
    values = []
    for epoch, obs in zip(STAGES, run["observations"], strict=True):
        final = epoch == z.EPOCHS
        words = names(seed) if final else z.names(seed, z.NEW)
        qs = panel(seed, final)
        y = t.decode(obs, code, qs, engine, 2)
        ref = evaluate(words[:12], words[:12], y)
        if final:
            main = evaluate(words[12:], words, y)
            g = {"single": [[h.hint(a, a, v) for v in z.CATEGORY] for a in words]}
            sel = h.selectivity(g, y)
            assert sel["specific"] == main["specific"] + evaluate(words[:12], words, y)["specific"]
            values.append(
                {
                    "reference": ref,
                    "main": main,
                    "sel": sel,
                    "category": sum(y[z.ask("value", i)] == v for i, v in z.CATEGORY.items()),
                }
            )
        else:
            values.append({"reference": ref})
    return values


def verify(data):
    take = {}
    plans = {}
    lexical = {}
    if data["version"] != 1:
        raise ValueError("archive version")
    for (seed, arm), run in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        assert (run["seed"], run["arm"]) == (seed, arm)
        seq, opts, code, indices = prepare(seed, arm)
        code.audit(run, seq, z.EPOCHS, opts, indices)
        words = names(seed)
        assert len(set(words)) == len(words) == 96
        assert set(z.names(seed, z.TRAIN)).isdisjoint(words)
        if arm != "letters":
            assert lexical.setdefault(seed, code.vocab) == code.vocab
        assert plans.setdefault((seed, arm in ("parts", "letters")), run["train"]) == run["train"]
        assert Counter(q.answer for q in chain.from_iterable(seq)) == dict.fromkeys(
            ("2.", "4.", "?."), 35328
        )
        last = run["curve"][-1]
        assert int(last["targets"]) == 211968
        assert (
            int(last["born"]) > 0
            if arm == "develop"
            else (int(last["neurons"]), int(last["edges"])) == (168, 3852)
        )
        measures = scores(run, data["engine"], code)
        assert measures[-1]["main"]["missing_n"] == 15960
        take.setdefault(arm, []).append(measures)
    return take


def describe(data):
    take = verify(data)
    scores = {}
    print(
        "arm twelve-by-epoch, 84 main first&second and complete, bare, joint, reliable, n-active-targets, category"
    )
    for arm, rows in take.items():
        scores[arm] = [s[-1]["main"] for s in rows]
        m = sum(scores[arm], Counter())
        print(
            arm,
            *(sum(s[j]["reference"]["complete"] for s in rows) for j in range(z.EPOCHS)),
            *(m[k] for k in ("both", "complete", "bare", "joint")),
            sum(x["complete"] >= 75 for x in scores[arm]),
            round(float(sum(s[-1]["sel"]["credit"] for s in rows)), 3),
            sum(s[-1]["category"] for s in rows),
        )
        print(
            "accuracy",
            *(m[k] for k in ("matched", "missing", "copied", "specific")),
            *(f"{m[k]}/{m[k + '-n']}" for k in ("near1", "near2", "near3", "far2", "far3")),
        )
        subset = [r for r in data["runs"] if r["arm"] == arm]
        for k in ("transitions", "neurons", "edges", "born", "formed", "pruned"):
            v = [int(run["curve"][-1][k]) for run in subset]
            print(k, min(v), max(v), end=" ")
        print()
        w.costs(subset)

    def contrast(x, y, k):
        delta = [a[k] - b[k] for a, b in zip(scores[x], scores[y], strict=True)]
        return sum(delta), sum(d > 0 for d in delta), delta.count(0), sum(d < 0 for d in delta)

    a = contrast("parts", "letters", "complete")
    b = contrast("bare", "parts", "bare")
    c = contrast("bare", "parts", "complete")
    print("primary", *a, a[0] >= 336 and a[1] >= 14)
    print("secondary", *b, *c, b[0] >= 336 and b[1] >= 14 and c[0] >= -84)
    print(
        "development",
        *contrast("develop", "bare", "complete"),
        *contrast("develop", "bare", "bare"),
    )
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
