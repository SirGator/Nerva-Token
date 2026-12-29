"""Does learning name equality first help when both names carry arbitrary values?"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_equality as e
import dialog_word_equality_lessons as v
import dialog_word_names as n
import dialog_word_reversal as rev
import dialog_word_steps as w

# Four successive sections of 1,224 batches. Names, training samples and
# the meaning of each section are never sent to the graph as metadata.
ARMS = {
    "value": ("XXUU", "ordered"),
    "near-value": ("RSXU", "ordered"),
    "warm": ("ENXU", "ordered"),
    "mixed": ("ENXU", "shuffle"),
    "joint": ("ENXU", "parallel"),
    "late": ("ENXU", "late"),
    "gradual": ("ENXU", "gradual"),
    "reverse": ("ERXU", "ordered"),
    "transition": ("ENRU", "ordered"),
    "overlap": ("ENRU", "late"),
    "near": ("ENSU", "ordered"),
    "marks": ("ENXU", "marked"),
}
EPOCHS = 8


def assignments(seed, kind, part=r.BALANCED, marked=False):
    for a, z in permutations(n.names(seed, part), 2):
        relation = n.relation(a, z)
        if kind == "R" and relation != "reverse":
            continue
        if kind == "S" and relation not in ("reverse", "same-first", "same-last"):
            continue
        copies = 4 if kind == "S" and relation == "reverse" else 1
        g = n.make_group(a, z, "|", "?", "bind")
        if marked:
            g = [
                w.Case(q.prompt[:2] + "|" + q.prompt[2:6] + "|" + q.prompt[6:] + "|", q.answer)
                for q in g
            ]
        yield from [g if kind == "U" else g[2:6]] * copies


def panel(seed, marked):
    eq = v.panel(seed, "after" if marked else "near")
    values = {
        part: list(assignments(seed, "U", pairs, marked))
        for part, pairs in (("train", r.BALANCED), ("novel", r.HELD))
    }
    return {p: values[p] + eq[p] for p in eq}, values, eq


def batches(seed, arm):
    codes, mode = ARMS[arm]
    eq = v.batches(seed, "after" if mode == "marked" else "near") if "E" in codes else []
    groups = []
    for i, c in enumerate(codes):
        if c in "EN":
            groups.append(eq[:1224] if c == "E" else eq[1224:])
        else:
            label = "both" if c in "XU" and c not in codes[:i] else f"bridge/{i}"
            groups.append(
                b.batches_for(
                    list(assignments(seed, c, marked=mode == "marked")), seed, label, 1224
                )
            )
    a, z, x, u = groups
    if mode == "shuffle":
        return w.arrange(a + z + x + u, seed, "bridge-shuffle")
    if mode == "parallel":
        return w.arrange(a + x, seed, "bridge-a") + w.arrange(z + u, seed, "bridge-b")
    if mode == "gradual":
        return a + w.arrange(z + x, seed, "bridge-middle") + u
    if mode == "late":
        return a + z[:612] + w.arrange(z[612:] + x, seed, "bridge-middle") + u
    return a + z + x + u


def settings(seed):
    return w.recipe(seed, EPOCHS, core=32, degree=24, ticks=1) + ["--response-wait", "2"]


def one(root, binary, arm, seed):
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        panel(seed, arm == "marks")[0],
        batches(seed, arm),
        settings(seed),
        EPOCHS,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for a, s in product(ARMS, b.SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    take = {}
    early = {}
    for (arm, seed), run in zip(product(ARMS, b.SEEDS), data["runs"], strict=True):
        groups, values, eq = panel(seed, arm == "marks")
        stats = b.check_run(
            data, run, arm, seed, batches(seed, arm), settings(seed), EPOCHS, groups
        )
        plain = e.panel(seed)
        if arm in ("warm", "transition", "near"):
            state = run["observations"][3]["sha256"]
            assert early.setdefault(seed, state) == state
        sub = {p: rev.strata(values, seed, p) for p in values}
        for row, d in zip(stats, run["observations"], strict=True):
            y = w.decode(d, b.questions(groups))
            z = {q.prompt.replace("|", ""): y[q.prompt] for q in b.questions(eq)}
            for part in ("train", "novel"):
                row[part] = b.diagnostics(values[part], y)
                row[part + "-eq"] = e.metrics(plain[part], z)
                for k, items in sub[part].items():
                    row[part + "-" + k] = b.diagnostics(items, y)
        take.setdefault(arm, []).append(stats)
    return take


def describe(data):
    print(
        "arm epoch equality train/test, bind train/train-reversed/novel hits and groups, reversed/first/last/different"
    )
    for mode, runs in verify(data).items():
        for i in (3, 5, 7):
            a, x = (b.aggregate(runs, part, i) for part in ("train", "novel"))
            print(
                mode,
                i + 1,
                *(b.aggregate(runs, k + "-eq", i)["complete"] for k in ("train", "novel")),
                a["complete"],
                b.aggregate(runs, "train-reverse", i)["complete"],
                x["exact"],
                x["complete"],
                *(b.aggregate(runs, "novel-" + k, i)["complete"] for k in e.CATEGORIES),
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
