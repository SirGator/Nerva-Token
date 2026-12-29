"""Same new name and query, different learned consequence of a familiar category."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_names as n
import dialog_word_steps as w

ALPHABET = w.SYMBOLS + "XYMN"
WORLDS = ("12", "21")
EPOCHS = 8
# Only A/B-style name ports and four literal category ports are observed.
# A training or scoring target may depend on the world. The inputs never do.
ARMS = {
    "class": "CCXXUUUU",
    "single": "SSXXUUUU",
    "joint-class": "CCXXUUUU",
    "joint-single": "SSXXUUUU",
    "both": "CSXXUUUU",
    "joint-both": "CSXXUUUU",
    "pair": "VVVVWWWW",
    "control": "XXXXUUUU",
}


def answer(c, world):
    if world not in WORLDS or c not in "XYMN" or len(c) != 1:
        raise ValueError((c, world))
    return ("12" + world)["XYMN".index(c)] + "."


def pair(a, z, alphabet, world):
    return [
        w.Case(a + i + "|" + z + j + "?" + q, answer(c, world))
        for i, j in product(alphabet, repeat=2)
        for q, c in ((a, i), (z, j))
    ]


def content(seed, world):
    known = n.names(seed, r.BALANCED)
    new = n.names(seed, r.HELD)
    segments = {"classes": [[w.Case(c + "?", answer(c, world)) for c in "XYMN"]]}
    for names, split in [(known, "known"), (new, "new")]:
        segments["single-" + split] = [
            [w.Case(a + c + "?" + a, answer(c, world)) for c in "XYMN"] for a in names
        ]
        for kind, idx in (("primary", "XY"), ("secondary", "MN")):
            segments[kind + "-" + split] = [
                pair(a, z, idx, world) for a, z in permutations(names, 2)
            ]
    # At scoring time only. Neither label is identifiable from this prompt.
    segments["absent"] = [[w.Case("?" + a, "..") for a in new]]
    return segments


def panel(items):
    return {
        "train": list(
            chain.from_iterable(
                items[k] for k in ("classes", "single-known", "primary-known", "secondary-known")
            )
        ),
        **{part: g for part, g in items.items() if part.endswith("-new") or part == "absent"},
    }


def batches(seed, arm, items):
    source = {
        "C": items["classes"],
        "S": items["single-known"],
        "U": items["primary-known"],
        "W": items["primary-known"] + items["secondary-known"],
    }
    source["X"] = [g[2:6] for g in source["U"]]
    source["V"] = [g[2:6] for g in source["W"]]
    seq = []
    codes = ARMS[arm]
    for i, c in enumerate(codes):
        seq += b.batches_for(source[c], seed, f"world/{c}/{codes[:i].count(c)}", 612)
    if arm.startswith("joint-"):
        # Keep equal exposure and preserve the order of the binding blocks.
        # Move the first two units into all eight, alternating in a fixed ratio.
        lessons, body = seq[:1224], seq[1224:]
        return [item for k in range(1224) for item in (lessons[k], *body[3 * k : 3 * k + 3])]
    return seq


def settings(seed):
    return w.recipe(seed, EPOCHS, core=32, degree=24, ticks=1, alphabet=ALPHABET) + [
        "--response-wait",
        "2",
    ]


def one(root, binary, arm, seed, world):
    items = content(seed, world)
    return b.run_graph(
        root,
        binary,
        arm + "-" + world,
        seed,
        panel(items),
        batches(seed, arm, items),
        settings(seed),
        EPOCHS,
        ALPHABET,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(one, root, binary, a, s, d) for a, s, d in product(ARMS, b.SEEDS, WORLDS)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def outcomes(g0, g1, y0, y1):
    """Both histories must succeed independently. Count complete name blocks across worlds."""
    result = Counter()
    for left, right in zip(g0, g1, strict=True):
        hits = []
        for a, b_case in zip(left, right, strict=True):
            if a.prompt != b_case.prompt:
                raise ValueError("the two worlds must share identical surface strings")
            x, z = y0[a.prompt], y1[a.prompt]
            if a.answer == "..":
                for guess in (x, z):
                    result["cases"] += 2
                    result["hits"] += sum(guess == target for target in ("1.", "2."))
                continue
            hits.append(a.answer == x and b_case.answer == z)
            result.update(
                cases=1,
                exact_both=hits[-1],
                correct=(a.answer == x) + (b_case.answer == z),
                same=x == z,
                changed=a.answer != b_case.answer,
                changed_both=(a.answer != b_case.answer) and hits[-1],
            )
        if hits:
            result.update(groups=1, complete=all(hits))
            if len(hits) == 8:
                result.update(
                    equal_hits=sum(hits[:2] + hits[6:]),
                    conflict_left=hits[2] + hits[4],
                    conflict_right=hits[3] + hits[5],
                    both_conflicts=all(hits[2:6]),
                )
    if result["cases"] == result["changed"]:
        # NERVA.Dynamics.CounterfactualTransfer.counts, including invalid replies.
        h, p, u, n = (result[k] for k in ("correct", "exact_both", "same", "cases"))
        assert 2 * p <= h <= n + p and p + u <= n
    return result


def verify(data):
    take = {}
    controls = {}
    for (arm, seed, world), run in zip(product(ARMS, b.SEEDS, WORLDS), data["runs"], strict=True):
        items = content(seed, world)
        groups = panel(items)
        seq = batches(seed, arm, items)
        b.check_run(
            data, run, arm + "-" + world, seed, seq, settings(seed), EPOCHS, groups, ALPHABET
        )
        rows = [w.decode(obs, b.questions(groups), ALPHABET) for obs in run["observations"]]
        inputs = w.sha("".join(q.prompt + "\n" for q in chain.from_iterable(seq)))
        if world == "12":
            first = items, rows, inputs, run["final"]
        else:
            g, base, ref, reference = first
            assert inputs == ref
            if arm == "control":
                assert run["final"] == reference and base == rows
            cases = [
                {part: outcomes(g[part], items[part], y, z) for part in items}
                for y, z in zip(base, rows, strict=True)
            ]
            take.setdefault(arm, []).append(cases)
        if arm.startswith("joint-"):
            assert (
                w.sha(w.prepare(seq[::4] + [x for i, x in enumerate(seq) if i % 4], EPOCHS)[0])
                == controls[arm[6:], seed, world]
            )
        else:
            controls[arm, seed, world] = run["train"]
    return take


def describe(data):
    print(
        "arm epoch classes M/N, one-name new both worlds M/N, primary known/new, secondary known/new, secondary new exact/paired/unchanged, absent"
    )
    for mode, runs in verify(data).items():
        for i in (1, 3, 7):
            a, x, z, y, p, q, u = (
                b.aggregate(runs, k, i)
                for k in (
                    "classes",
                    "single-new",
                    "primary-known",
                    "primary-new",
                    "secondary-known",
                    "secondary-new",
                    "absent",
                )
            )
            assert (
                q["changed"] == q["cases"] == 3168
                and y["changed"] == 0
                and 2 * u["hits"] <= u["cases"]
            )
            print(
                mode,
                i + 1,
                a["changed_both"],
                x["changed_both"],
                z["complete"],
                y["complete"],
                p["complete"],
                q["complete"],
                q["correct"],
                q["exact_both"],
                q["same"],
                u["hits"],
            )
        print(
            "secondary",
            mode,
            q["equal_hits"],
            q["conflict_left"],
            q["conflict_right"],
            q["both_conflicts"],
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
