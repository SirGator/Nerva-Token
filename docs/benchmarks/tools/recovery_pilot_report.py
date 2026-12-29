"""Replay the acquisition screen without training. Only validation answers are used."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse

import dialog_roles
import dialog_word_steps as steps
from recovery.schedule import BATCH, batches, settings
from recovery.score import paired, split_panel
from recovery.tasks import WORLDS, World

TESTS = ("fact", "rule", "alias", "new-rule", "new-alias")


def verify(row):
    seed, style, passes = (row[k] for k in ("seed", "style", "passes"))
    w = World(seed, row["mapping"])
    sequence = list(batches(w, "A", passes, style=style))
    size = len(sequence) * BATCH
    corpus, plan = steps.prepare(sequence, 8)
    end = row["curve"][-1]
    obs = row["observations"]
    if (steps.sha(corpus) != row["train"] or steps.sha(plan) != row["plan"]
            or row["settings"] != settings(seed, 8)
            or int(end["update"]) != len(sequence) or int(end["targets"]) != 2 * size
            or int(end["transitions"]) != len(corpus) - size * 3
            or [v["epoch"] for v in obs] != [2, 4, 6, 8]
            or len({v["engine_sha256"] for v in obs}) != 1
            or row["final"] != obs[-1]["sha256"]):
        raise ValueError("unexpected acquisition schedule")
    return Counter(q.kind for b in sequence for q in b)


def screen(paths):
    by_seed = defaultdict(dict)
    for path in paths:
        data = dialog_roles.read(path)
        if data["version"] != 1:
            raise ValueError("unknown archive")
        for r in data["runs"]:
            key = r["style"], r["passes"], r["seed"]
            if r["mapping"] in by_seed[key]:
                raise ValueError("duplicate pilot")
            by_seed[key][r["mapping"]] = r
    return by_seed


def verify_repeat(rows, path):
    repeated = screen([path])
    total = 0
    for key, worlds in repeated.items():
        for m, r in worlds.items():
            verify(r)
            source = rows[key][m]
            for a, b in zip(source["observations"], r["observations"], strict=True):
                if any(a[k] != b[k] for k in ("sha256", "questions", "outputs", "options")):
                    raise ValueError("unmatched repeat")
                total += len(a["outputs"]) // 2
    if not total:
        raise ValueError("empty repeat")
    print("identical observations", total)


def report(rows, every=False):
    totals = defaultdict(Counter)
    for (style, passes, seed), pair in rows.items():
        counts = [verify(r) for r in pair.values()]
        if any(c != counts[0] for c in counts):
            raise ValueError("unmatched doses")
        worlds = WORLDS if len(pair) == 2 else ("12",)
        for i in range(4):
            scores = paired({m: split_panel(World(seed, m), "A", "valid", r["observations"][i])
                             for m, r in pair.items()}, worlds=worlds)
            if every or i == 3:
                print(style, passes, seed, "+".join(worlds), 2 * i + 2,
                      *(f"{sum(scores[t].groups.values())}/{len(scores[t].groups)}"
                        f"({scores[t].mean(individual=True):.1%})" for t in TESTS))
        print("  sequences", *(counts[0][k] for k in TESTS[:3]))
        totals[style, passes, worlds].update({k: sum(scores[k].groups.values()) for k in TESTS})
    print("total complete", *TESTS)
    for (style, passes, worlds), c in totals.items():
        print(style, passes, "+".join(worlds), *(c[k] for k in TESTS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--all", action="store_true", help="include all four observations")
    parser.add_argument("--replay", type=Path, help="verify matching exports and predictions")
    args = parser.parse_args()
    print("style passes seed worlds epoch", *TESTS)
    rows = screen(args.files)
    report(rows, args.all)
    if args.replay:
        verify_repeat(rows, args.replay)


if __name__ == "__main__":
    main()
