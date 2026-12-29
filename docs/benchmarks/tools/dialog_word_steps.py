"""Development before transfer. Use the same plain symbols for all tasks."""

import argparse
import csv
import hashlib
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain, combinations, permutations, product
from pathlib import Path
from types import SimpleNamespace

import assistant_run as engines
import dialog_role_check as check
import dialog_roles as r

SYMBOLS = "ABCDEF12?|."
TASKS = ("letter", "copy", "index", "choose", "bind")
ARMS = ("ordered", "mixed", *TASKS)
SEEDS = range(16530, 16542)
BATCH = 24
UPDATES = 306


@dataclass(frozen=True)
class Case:
    prompt: str
    answer: str

    @property
    def key(self):
        return self.prompt

    @property
    def limit(self):
        return len(self.answer)


def blocks(task, pairs):
    names = r.orientations(pairs)
    if task == "letter":
        yield [Case(c + "?", c + ".") for c in r.LETTERS]
    elif task == "copy":
        for p in pairs:
            yield [Case(w + "?", w + ".") for w in (p, p[::-1])]
    elif task == "index":
        for p in pairs:
            yield [Case(w + str(i + 1), w[i] + ".") for w in (p, p[::-1]) for i in (0, 1)]
    elif task == "choose":
        for u, v in combinations(names, 2):
            yield [
                Case(a + "|" + b + str(i + 1), x + ".")
                for a, b in ((u, v), (v, u))
                for i, x in enumerate((a, b))
            ]
    elif task == "bind":
        for a, b in permutations(names, 2):
            yield [
                Case(a + i + "|" + b + j + "?" + w, c + ".")
                for i, j in product("12", repeat=2)
                for w, c in ((a, i), (b, j))
            ]
    elif task == "absent":
        # No information about the hidden class. No single correct target.
        for w in names:
            yield [Case("?" + w, "..")]
    else:
        raise ValueError(f"unknown task {task}")


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def arrange(groups, seed, label):
    # Sort a complete pass by keyed digests, independently of the graph RNG.
    return [
        g
        for _, g in sorted((sha(f"word-steps/{seed}/{label}/{i}"), g) for i, g in enumerate(groups))
    ]


@lru_cache(maxsize=128)
def lesson(seed, task):
    groups = list(blocks(task, check.rename(r.BALANCED, seed)))
    count, residue = divmod(BATCH * UPDATES, sum(map(len, groups)))
    assert not residue and all(BATCH % len(x) == 0 for x in groups)
    seq = [
        case
        for i in range(count)
        for group in arrange(groups, seed, f"{task}/{i}")
        for case in group
    ]
    return tuple(tuple(seq[i : i + BATCH]) for i in range(0, len(seq), BATCH))


def curriculum(seed, arm):
    full = arm in ("ordered", "mixed")
    seq = [batch for task in (TASKS if full else [arm]) for batch in lesson(seed, task)]
    if arm == "mixed":
        seq = arrange(seq, seed, "mix")
    batches = tuple(seq)
    assert len(batches) == UPDATES * (5 if full else 1)
    return batches


@lru_cache(maxsize=32)
def panel(seed):
    items = {}
    for g, pairs in [("train", r.BALANCED), ("novel", r.HELD)]:
        for task in TASKS + ("absent",):
            if (task == "letter" and g == "novel") or (task == "absent" and g == "train"):
                continue
            items[task, g] = list(blocks(task, check.rename(pairs, seed)))
    return items


def tasks(seed):
    return [q for groups in panel(seed).values() for group in groups for q in group]


def prepare(batches, epochs, *, checkpoints=None):
    corpus = "".join(f"{r.prompt}\t{r.answer}\n" for r in chain.from_iterable(batches))
    if checkpoints is None:
        length, rest = divmod(sum(map(len, batches)), epochs)
        assert not rest and all(len(x) == len(batches[0]) for x in batches)
        plan = "".join(f"{i * length}..{(i + 1) * length}\n" for i in range(epochs))
        return corpus, plan
    if not batches or epochs <= 0 or not batches[0] or any(len(x) != len(batches[0]) for x in batches):
        raise ValueError("expected equal nonempty batches")
    if (len(checkpoints) != epochs + 1 or checkpoints[0] != 0 or checkpoints[-1] != len(batches)
            or any(type(i) is not int for i in checkpoints)
            or any(i >= j for i, j in zip(checkpoints, checkpoints[1:]))):
        raise ValueError("invalid update checkpoints")
    size = len(batches[0])
    plan = "".join(f"{i * size}..{j * size}\n" for i, j in zip(checkpoints, checkpoints[1:]))
    return corpus, plan


def recipe(
    seed,
    epochs,
    batch=BATCH,
    core=16,
    degree=12,
    ticks=4,
    memory=0.3,
    gate=(-4, 8, -0.5),
    plastic=False,
    writes=0.65,
    rate=0.005,
    alphabet=SYMBOLS,
):
    args = [
        epochs,
        batch,
        0,
        core,
        degree,
        ticks,
        rate,
        seed,
        "plastic" if plastic else "fixed",
        "--initial-memory",
        memory,
        "--writes",
        writes,
        -0.5,
        12,
        -6,
        -12,
        "--bias-adam",
        1,
        "--ordered",
        "--alphabet",
        alphabet,
        "--lessons",
        "plan.txt",
    ]
    if gate is not None:
        args += ["--cell-gate", *gate]
    return list(map(str, args))


def execute(
    root, binary, batches, epochs, settings, save=True, device=None, *, lexicon=None, limits=None,
    checkpoints=None,
):
    root.mkdir(parents=True)
    corpus, plan = prepare(batches, epochs, checkpoints=checkpoints)
    (root / "train.tsv").write_text(corpus, encoding="utf-8")
    (root / "plan.txt").write_text(plan, encoding="utf-8")
    if lexicon is not None:
        if "--lexicon" not in settings or settings[settings.index("--lexicon") + 1] != "vocab.txt":
            raise ValueError("specify --lexicon vocab.txt for plain subword runs")
        (root / "vocab.txt").write_text(lexicon, encoding="ascii")
    if limits is not None:
        if (
            "--prompt-merges" not in settings
            or settings[settings.index("--prompt-merges") + 1] != "limits.txt"
        ):
            raise ValueError("specify --prompt-merges limits.txt for variable prompt segmentation")
        (root / "limits.txt").write_text(limits, encoding="ascii")
    command = [binary] + ([] if device is None else ["--device", str(device)])
    command += ["train", root / "train.tsv", root / "model.nvt", *settings]
    if save:
        command += ["--save-every", "1", root / "saves"]
    with (root / "curve.tsv").open("x") as out, (root / "train.log").open("x") as log:
        start = time.monotonic()
        with subprocess.Popen(command, stdout=out, stderr=log) as proc:
            stats = engines.finish(proc, start)
    with (root / "curve.tsv").open() as f:
        curve = list(csv.DictReader(f, delimiter="\t"))
    final = engines.digest(root / "model.nvt")
    return {
        "train": sha(corpus),
        "plan": sha(plan),
        **({"lexicon": sha(lexicon)} if lexicon is not None else {}),
        **({"limits": sha(limits)} if limits is not None else {}),
        "costs": stats,
        "settings": settings,
        "curve": curve,
        "final": final,
    }


def freeze(binary, root, epoch):
    path = root / f"{epoch}.nvt"
    start = time.monotonic()
    with subprocess.Popen(
        [binary, "freeze", root / "saves" / f"epoch-{epoch:06}.nvs", path],
        stderr=subprocess.DEVNULL,
    ) as proc:
        stats = engines.finish(proc, start)
    return path, stats


def predict(binary, path, cases, alphabet=SYMBOLS, *, wait=0, probe_write_scale=None):
    opts = SimpleNamespace(
        binary=binary,
        checkpoint=path,
        plain=True,
        device=None,
        label="sequence",
        response_wait=wait,
        probe_write_scale=probe_write_scale,
    )
    d = engines.direct(opts, cases)
    values = []
    for q, row in zip(cases, d.pop("records"), strict=True):
        assert (
            row["stop"] == "length"
            and row["prompt_tokens"] == len(q.prompt)
            and row["tokens"] == q.limit
        )
        assert row["text"] == "".join(alphabet[j] for j in row["ids"])
        values.append(row["text"])
    d["outputs"] = "".join(values)
    d["questions"] = sha("".join(f"{q.prompt}\t{q.limit}\n" for q in cases))
    return d


def one(root, binary, arm, seed):
    root = root / arm / str(seed)
    batches = curriculum(seed, arm)
    epochs = len(batches) // UPDATES
    run = execute(root, binary, batches, epochs, recipe(seed, epochs))
    observations = []
    for i in range(epochs):
        path, stats = freeze(binary, root, i + 1)
        result = predict(binary, path, tasks(seed))
        observations.append(dict(**result, freeze=stats))
    assert observations[-1]["sha256"] == run["final"]
    return dict(arm=arm, seed=seed, **run, observations=observations)


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, arm, seed) for arm, seed in product(ARMS, SEEDS)]
        return {
            "version": 1,
            "engine": engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def decode(d, cases, alphabet=SYMBOLS):
    assert d["questions"] == sha("".join(f"{q.prompt}\t{q.limit}\n" for q in cases))
    out = d["outputs"]
    assert set(out) <= set(alphabet) and len(out) == sum(q.limit for q in cases)
    it = iter(out)
    return {q.prompt: "".join(next(it) for _ in range(q.limit)) for q in cases}


def score(groups, outputs):
    counts = Counter()
    for group in groups:
        hits = 0
        for q in group:
            y = outputs[q.prompt]
            hits += int(y == q.answer)
            counts.update(
                n=1, first=y[0] == q.answer[0], word=y[:-1] == q.answer[:-1], end=y[-1] == "."
            )
        counts.update(groups=1, complete=hits == len(group), exact=hits)
    return counts


def summarize(seed, d):
    cases = tasks(seed)
    output = decode(d, cases)
    assert len(output) == len(cases)
    results = {}
    for (task, part), groups in panel(seed).items():
        if task == "absent":
            # Pair two equally possible worlds with the same observation.
            hits = sum(
                output[q.prompt] == label for g in groups for q in g for label in ("1.", "2.")
            )
            assert hits <= len(groups)
            results["absent"] = Counter(hits=hits, n=len(groups) * 2)
        else:
            results[task + "-" + part] = score(groups, output)
    return results


def binding_diagnostics(seed, obs):
    output = decode(obs, tasks(seed))
    same = Counter()
    for block in panel(seed)["bind", "novel"]:
        wins = 0
        for i, q in enumerate(block):
            k = (i % 2, q.prompt[2] == q.prompt[6])
            hit = output[q.prompt] == q.answer
            wins += hit
            same[k] += hit
            same["last"] += output[q.prompt] == q.prompt[6] + "."
        same["above_six"] += wins > 6
    return same


def verify(data):
    all_runs = {}
    for (arm, seed), run in zip(product(ARMS, SEEDS), data["runs"], strict=True):
        assert (arm, seed) == (run["arm"], run["seed"])
        batches = curriculum(seed, arm)
        epochs = len(batches) // UPDATES
        text, plan = prepare(batches, epochs)
        assert [sha(text), sha(plan)] == [run["train"], run["plan"]]
        assert run["settings"] == recipe(seed, epochs)
        assert (
            len(run["observations"]) == epochs and run["final"] == run["observations"][-1]["sha256"]
        )
        assert all(obs["engine_sha256"] == data["engine"] for obs in run["observations"])
        last = run["curve"][-1]
        assert int(last["targets"]) == sum(q.limit for q in chain.from_iterable(batches))
        assert int(last["transitions"]) == sum(
            len(q.prompt) + q.limit - 1 for q in chain.from_iterable(batches)
        )
        assert int(last["update"]) == len(batches)
        assert all(int(x["neurons"]) == 38 and int(x["edges"]) == 382 for x in run["curve"])
        assert [
            x["phase"]
            for x in run["curve"]
            if int(x["update"]) in (len(batches) // 4, len(batches) // 2, len(batches))
        ] == ["Development", "Consolidation", "FineTuning"]
        assert all(w not in text for w in r.orientations(check.rename(r.HELD, seed)))
        if arm == "mixed":
            assert Counter(batches) == Counter(curriculum(seed, "ordered"))
        all_runs.setdefault(arm, []).append([summarize(seed, obs) for obs in run["observations"]])
    return all_runs


def costs(runs):
    for records in (
        [x["costs"] for x in runs],
        [y for x in runs for y in x["observations"]],
        [y["freeze"] for x in runs for y in x["observations"]],
    ):
        print(
            "cpu,KiB",
            round(sum(r["cpu_s"] for r in records), 3),
            max(r["peak_rss_kib"] for r in records),
        )


def describe(data):
    for arm, rows in verify(data).items():
        counts = sum(
            (
                binding_diagnostics(row["seed"], row["observations"][-1])
                for row in data["runs"]
                if row["arm"] == arm
            ),
            Counter(),
        )
        print(arm, "novel binding", dict(counts))
        for stage, records in enumerate(zip(*rows, strict=True)):
            print(stage + 1, end=" ")
            for key in records[0]:
                scores = [x[key] for x in records]
                if key == "absent":
                    print(sum(c["hits"] for c in scores), end=" ")
                else:
                    meet = sum(5 * c["complete"] >= 4 * c["groups"] for c in scores)
                    print(
                        f"{key}={sum(c['first'] for c in scores)}/{sum(c['exact'] for c in scores)}/{sum(c['complete'] for c in scores)}({meet})",
                        end=" ",
                    )
            print()
    costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive))
