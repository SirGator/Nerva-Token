"""Follow German instructions to output or omit a letter, including later corrections."""

import argparse
import tempfile
from collections import Counter
from itertools import chain, product
from pathlib import Path

import dialog_plain_lexicon as lex
import dialog_word_rule_check as q
import dialog_word_rule_spacing as spacing

s, u, w, r = q.s, q.u, q.w, q.r
SEEDS = u.SEEDS
VERBS = ("Gib", "Lass")
RANKS = ("ersten", "zweiten")
DIRECTIVES = tuple(product(range(2), repeat=2))
# Direct letter pairs separated by a space. The lexical BPE never sees a multi-letter name.
ALPHABET = "".join(
    dict.fromkeys(r.LETTERS + "?. " + " ".join(VERBS + RANKS + ("den", "Buchstaben", "aus")))
)
MERGES = 64
WAIT = 1
EPOCHS = 4
PLANS = ("mix", "early", "blocked", "single")
MODELS = ("back4", "growth", "fast")
ARMS = {f"{kind}-{plan}": (kind, plan) for plan, kind in product(PLANS, MODELS)}


def command(verb, rank):
    return f"{VERBS[verb]} den {RANKS[rank]} Buchstaben aus. "


def ask(word, role, order=None):
    text = command(*order) if order is not None else ""
    return w.Case(text + word[0] + " " + word[1] + "?", word[role] + ".")


def trajectory(words, at, directives):
    if not at or at[0] != 0 or tuple(sorted(set(at))) != at or at[-1] >= len(words):
        raise ValueError("bad command offsets")
    instructions = dict(zip(at, directives, strict=True))
    out = []
    for j, word in enumerate(words):
        if j in instructions:
            verb, rank = instructions[j]
            role = verb ^ rank
        out.append(ask(word, role, instructions.get(j)))
    return tuple(out)


def fresh(seed):
    return {
        key: [[ask(word, v ^ k, (v, k)) for v, k in DIRECTIVES] for word in s.n.names(seed, pairs)]
        for key, pairs in (("train", r.BALANCED), ("novel", r.HELD))
    }


def batches(seed, plan, updates=s.UPDATES):
    if plan not in PLANS or updates % 120:
        raise ValueError("need complete assignment blocks")
    first = []
    late = []
    order = []
    # Within each pair of matched trajectories use the same verb and opposite ranks.
    for i, group in enumerate(spacing.batches(seed, "shuffle", updates)):
        prefix = []
        for j, row in enumerate(group):
            word = row.prompt[-3:-1]
            if j % 12 == 0 or len(row.prompt) == 4:
                selected = int(row.prompt[0]) - 1
            if row.answer != word[selected] + ".":
                raise ValueError("inconsistent abstract lesson")
            if plan == "single" or len(row.prompt) == 4:
                prefix.append(ask(word, selected, (i % 2, (i % 2) ^ selected)))
            else:
                prefix.append(ask(word, selected))
        order.append(tuple(prefix))
        (first if i % 2 == 0 else late).append(order[-1])
    if plan == "blocked":
        return first + late
    if plan == "early":
        # Separate the verbs at first, then alternate both.
        n = updates // 4
        return first[:n] + late[:n] + order[2 * n :]
    return order


def vocabulary(training):
    # The first prompt exemplifying each instruction is sufficient. The
    # only multi-letter strings are the ordinary words in the instruction.
    chosen = {}
    for row in chain.from_iterable(training):
        for d in DIRECTIVES:
            if row.prompt.startswith(command(*d)):
                chosen.setdefault(d, row)
        if len(chosen) == 4:
            break
    forms = [chosen[d] for d in DIRECTIVES]
    code = lex.Code(ALPHABET, MERGES, forms)
    if {len(code.encode(command(*d))) for d in DIRECTIVES} != {11}:
        raise ValueError("unequal command duration")
    return code, lex.selection(training, forms)


def settings(seed, spec):
    kind, plan = spec
    base = "growth" if kind == "growth" else "back4"
    a = q.settings(seed, (base, 1))
    a[2] = str(MERGES)
    a[a.index("--alphabet") + 1] = ALPHABET
    if kind == "fast":
        a[a.index("--initial-memory") + 1] = "0.3"
        a[a.index("--cell-gate") + 1] = "-4"
    if plan == "single":
        j = a.index("--turns")
        del a[j : j + 2]
    return a + ["--lexicon", "vocab.txt"]


def runs(seed, ages=(0, 3, 15)):
    # Unseen pairs following answers identical under both roles.
    for group, age, words, at, _ in u.cases(seed, ages):
        if group == "neutral":
            yield group, age, words, at, tuple(product(DIRECTIVES, repeat=2))
    # One instruction, all intermediate decisions depend on its meaning.
    for (group, length), words in s.episodes(seed, ages=(), rounds=8):
        if group == "sequence":
            yield group, length, words, (0,), tuple((e,) for e in DIRECTIVES)


def requests(panel, code, ticks):
    for _, _, words, at, options in panel:
        for branch in options:
            clock = 0
            for j, row in enumerate(trajectory(words, at, branch)):
                clock += len(code.encode(row.prompt)) * ticks + WAIT
                fields = ("", "0", "intact", row.prompt.encode().hex(), "generate=2")
                yield clock, "\t".join((*fields, *(("carry",) if j else ()))) + "\n"
                clock += 2 * ticks


def probe(path, seed, binary, code, ticks):
    rows = list(requests(runs(seed), code, ticks))

    def pack(stream):
        data = bytearray()
        for (clock, _), line in zip(rows, stream, strict=True):
            actual, a, b = map(int, line.split())
            if actual != clock or not all(i in range(len(code.vocab)) for i in (a, b)):
                raise ValueError("bad answer or wrong clock")
            data.extend(u.d.PAIR.pack(a, b))
        return bytes(data)

    return u.d.paths.replay(
        [binary, "timeline", path, "--response-wait", str(WAIT)], "".join(v for _, v in rows), pack
    )


def one(root, binary, name, seed, spec, training, design):
    code, selection = vocabulary(training)
    target = root / name / str(seed)
    args = design(seed, spec)
    record = w.execute(target, binary, training, EPOCHS, args, lexicon=selection)
    qs = u.b.questions(fresh(seed))
    inventory = lex.inventory(binary, target, ALPHABET, MERGES, [a.prompt for a in qs], code)
    obs = []
    for i in range(1, EPOCHS + 1):
        m, stats = w.freeze(binary, target, i)
        obs.append(dict(**lex.predict(binary, m, qs, code, WAIT), freeze=stats))
    if obs[-1]["sha256"] != record["final"]:
        raise ValueError("wrong endpoint")
    stream = probe(m, seed, binary, code, int(args[5]))
    result = dict(seed=seed, arm=name, observations=obs, stream=stream, **inventory, **record)
    r.write(target / "measurements.json.gz", result)
    return result


def train(root, binary, jobs, arms=ARMS, seeds=SEEDS):
    return s.train_grid(root, binary, jobs, arms, seeds, settings, batches, one)


def train_cached(
    root,
    binary,
    jobs,
    arms,
    seeds,
    design,
    series,
    resume=False,
    *,
    encode=None,
    execute=None,
):
    """Publish a whole measured graph at once. Ignore unfinished temporary products."""
    engine = w.engines.digest(binary)
    if encode is None:
        encode = vocabulary
    if execute is None:
        execute = one

    def publish(directory, program, name, seed, spec, training, settings_fn):
        dest = directory / name / str(seed)
        if resume and dest.exists():
            v = r.read(dest / "measurements.json.gz")
            if v["arm"] != name or v["seed"] != seed:
                raise ValueError("unexpected completed run")
            code, selection = encode(training)
            code.audit(v, training, EPOCHS, settings_fn(seed, spec), selection)
            if w.engines.digest(dest / "model.nvt") != v["final"]:
                raise ValueError("different saved endpoint")
            for i, obs in enumerate(v["observations"], 1):
                if (
                    obs["engine_sha256"] != engine
                    or w.engines.digest(dest / f"{i}.nvt") != obs["sha256"]
                ):
                    raise ValueError("incompatible frozen stage or binary")
            return v
        with tempfile.TemporaryDirectory(dir=directory, prefix=".work-") as work:
            v = execute(Path(work), program, name, seed, spec, training, settings_fn)
            completed = Path(work) / name / str(seed)
            measurement = completed / "measurements.json.gz"
            if not measurement.exists():
                r.write(measurement, v)
            dest.parent.mkdir(exist_ok=True)
            completed.rename(dest)
            return v

    return s.train_grid(root, binary, jobs, arms, seeds, design, series, publish, resume=resume)


def unpack(record, code, outputs):
    seed = record["seed"]
    ticks = int(record["settings"][5])
    schedule = "".join(v for _, v in requests(runs(seed), code, ticks))
    rows = u.d.paths.unpack(record["stream"], u.d.PAIR, schedule)

    def decode():
        ids = next(rows, None)
        if ids is None:
            raise ValueError("truncated trial")
        return code.decode(ids)

    for kind, age, words, at, options in runs(seed):
        by = {}
        prefixes = {}
        for branch in options:
            replies = tuple(decode() for _ in words)
            if kind == "sequence":
                first = trajectory(words, at, branch)[0]
                if outputs[first.prompt] != replies[0]:
                    raise ValueError("first request disagrees with isolated test")
            if len(at) == 2:
                prefix = replies[: at[1]]
                if prefixes.setdefault(branch[0], prefix) != prefix:
                    raise ValueError("future instruction affected earlier replies")
            by[branch] = replies
        yield kind, age, words, at, by
    if next(rows, None) is not None:
        raise ValueError("extra answers")


def outcomes(observations):
    c = Counter()
    retained = {}
    for kind, age, words, at, by in observations:
        if set(by) != set(product(DIRECTIVES, repeat=len(at))):
            raise ValueError("missing instruction")
        full = {}
        for branch, replies in by.items():
            items = trajectory(words, at, branch)
            hits = [q.answer == y for q, y in zip(items, replies, strict=True)]
            full[branch] = all(hits)
            c[kind, age, "trajectories"] += all(hits)
            if kind == "sequence":
                for j, correct in enumerate(hits, 1):
                    c["sequence", "round", j] += correct
            else:
                first, last = branch
                c[age, "end"] += hits[-1]
                c[age, "neutral"] += all(hits[:-1])
                c[age, "prior"] += replies[-1] == words[-1][first[0] ^ first[1]] + "."
                c[age, "same-verb" if first[0] == last[0] else "changed-verb"] += all(hits)
                c[
                    age,
                    "changed-role" if (first[0] ^ first[1]) != (last[0] ^ last[1]) else "same-role",
                ] += all(hits)
        c[kind, age, "full"] += all(full.values())
        if kind == "neutral":
            # Pair exactly the same history and final ordered pair across delays.
            key = words[: at[1]], words[-1]
            trials = retained.setdefault(key, {})
            if age in trials:
                raise ValueError("duplicate neutral history and delay")
            trials[age] = all(full.values())
            for verb in range(2):
                c[age, "fixed", verb] += all(
                    y for (i, j), y in full.items() if i[0] == j[0] == verb
                )
    c["families"] = len(retained)
    c["joint"] = sum(delays == {0: True, 3: True, 15: True} for delays in retained.values())
    return c


def scores(v, code, engine):
    c = Counter()
    data = fresh(v["seed"])
    qs = u.b.questions(data)
    for i, obs in enumerate(v["observations"], 1):
        output = lex.decode(obs, code, qs, engine, WAIT)
        for group, grid in data.items():
            for cols in grid:
                hits = [output[q.prompt] == q.answer for q in cols]
                c[i, group, "all"] += all(hits)
                c[i, group, "answers"] += sum(hits)
                c[i, group, "gib"] += all(hits[:2])
                c[i, group, "lass"] += all(hits[2:])
                c[i, group, "pair"] += sum(all(hits[k::2]) for k in range(2))
    c.update(outcomes(unpack(v, code, output)))
    if c["families"] != 72:
        raise ValueError("missing matched neutral controls")
    if c[EPOCHS, "novel", "answers"] * 12 != c["sequence", "round", 1]:
        raise ValueError("fresh hit totals differ from first turn")
    return c


def verify(data, arms=ARMS, seeds=SEEDS, design=settings, series=batches):
    out = {}
    previous = None
    for (seed, name), v in zip(product(seeds, arms), data["runs"], strict=True):
        if (v["seed"], v["arm"]) != (seed, name):
            raise ValueError("mismatched graph identity")
        spec = arms[name]
        if (seed, spec[1]) != previous:
            training = series(seed, spec[1])
            code, selection = vocabulary(training)
            previous = seed, spec[1]
            novel = set(s.n.names(seed, r.HELD))
            if any(row.prompt[-4:-1:2] in novel for row in chain.from_iterable(training)):
                raise ValueError("novel pair leaked into practice")
        code.audit(v, training, EPOCHS, design(seed, spec), selection)
        out[seed, name] = scores(v, code, data["engine"])
    return out


def describe(data, arms=ARMS, seeds=SEEDS, design=settings, series=batches):
    by = verify(data, arms, seeds, design, series)
    print(
        "arm train-four unseen-four-by-epoch gib-two lass-two same-rank answers 8-full 8-answers 8-last | by delay: full trajectories same-verb mixed-verb keep switch gib lass"
    )
    for name in arms:
        c = sum((by[seed, name] for seed in seeds), Counter())
        print(
            name,
            c[EPOCHS, "train", "all"],
            *(c[i, "novel", "all"] for i in range(1, 5)),
            *(c[EPOCHS, "novel", k] for k in ("gib", "lass", "pair", "answers")),
            c["sequence", 8, "full"],
            c["sequence", 8, "trajectories"],
            c["sequence", "round", 8],
        )
        for a in (0, 3, 15):
            print(
                name,
                a,
                c["neutral", a, "full"],
                c["neutral", a, "trajectories"],
                *(c[a, k] for k in ("same-verb", "changed-verb", "same-role", "changed-role")),
                *(c[a, "fixed", i] for i in range(2)),
            )
        print("all-delays", name, c["joint"], c["families"])
    w.costs(data["runs"])
    costs = [v["stream"]["costs"] for v in data["runs"]]
    print(
        "CPU-s and peak KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs)
    )
    return by


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(r.read(v.archive))
