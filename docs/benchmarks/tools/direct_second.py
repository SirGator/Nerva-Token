"""Exchange synaptic gains before the second verb while holding the first answer fixed."""
import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import mean
import tempfile

from direct_binding_swap import decompose
from direct_data import read
from direct_frozen_binding import grouped
from direct_stories import write
from direct_windows import ROOT, run

TIMES = ("word", "13", "16", "17", "19", "21", "22")


def analyze(rows, previous, teacher):
    if len(previous) != 96 or [int(r["row"]) for r in previous] != list(range(96)):
        raise ValueError("missing reference scenarios")
    if len(rows) != 48*len(TIMES):
        raise ValueError("wrong number of interventions")
    controls, results = {}, []
    for t in TIMES:
        values = [r for r in rows if r["after"] == (r["word"] if t == "word" else t)]
        if sorted(int(r[k]) for r in values for k in ("i", "j")) != list(range(96)):
            raise ValueError("not a pairing of all histories")
        for r in values:
            i, j = int(r["i"]), int(r["j"])
            x, y = [previous[k] for k in (i, j)]
            p, q = [(z["prompt"]+" "+z["target"]).split() for z in (x, y)]
            word = int(r["word"])
            target = r["first"], r["other"]
            if (i >= j or word not in (6, 12) or p[word-4] != p[20] or target != (p[22], q[22])
                    or [k for k, (a, b) in enumerate(zip(p, q, strict=True)) if a != b] != [word-1, 22]):
                raise ValueError("unmatched first answer or contrast")
            control = tuple(r[k] for k in ("j", "aa", "bb", "off_a", "off_b", "d_aa", "d_bb"))
            if controls.setdefault(i, control) != control:
                raise ValueError("different pre-intervention trajectories")
            if t == "22" and any(r[a] != r[b] for a, b in (
                    ("aa", "ab"), ("ba", "bb"), ("d_aa", "d_ab"), ("d_ba", "d_bb"))):
                raise ValueError("immediate effect without computation")
        for position in ("all", "6", "12"):
            selection = [r for r in values if position in ("all", r["word"])]
            if len(selection) != (48 if position == "all" else 24):
                raise ValueError("unbalanced timing")
            counts, effects = Counter(), []
            for r in selection:
                x, y = r["first"], r["other"]
                natural, swapped = (r["aa"], r["bb"]), (r["ab"], r["ba"])
                counts["on"] += int(x == r["aa"]) + int(y == r["bb"])
                counts["off"] += int(x == r["off_a"]) + int(y == r["off_b"])
                counts["changed"] += int(r["aa"] != r["ab"]) + int(r["ba"] != r["bb"])
                if natural == (x, y):
                    counts["correct"] += 1
                    counts["keep"] += int(swapped == natural)
                    counts["donor"] += int(swapped == (y, x))
                effects.append(decompose(r))
            if position == "all" and (counts["on"], counts["off"]) != teacher:
                raise ValueError("second verb count differs from the original frozen replay")
            result = dict(position=position, after=t, **{k: counts[k] for k in
                          ("on", "off", "changed", "correct", "keep", "donor")})
            for field, scores in zip(("total", "trace", "rest", "absolute_interaction"), zip(*effects), strict=True):
                result[field] = f"{mean(scores):.8f}"
            results.append(result)
    return results


def audit(directory, reference):
    key = ("arm", "seed")
    expected = grouped(reference / "free.tsv", key, "validation")
    totals = grouped(reference / "results.tsv", key)
    metadata = grouped(directory / "resources.tsv", key)
    data = grouped(directory / "predictions.tsv", key)
    if not metadata or not set(metadata) == set(data) == set(expected) == set(totals):
        raise ValueError("unmatched models")
    summary, elapsed, rss = [], 0, 0
    for k, resources in metadata.items():
        [m] = resources
        if (len(bytes.fromhex(m["sha256"])) != 32 or any(r["sha256"] != m["sha256"] for r in expected[k]+totals[k])
                or not 0 < float(m["elapsed_seconds"]) < math.inf or int(m["peak_rss_kib"]) <= 0):
            raise ValueError("model or resource mismatch")
        if [r["stage"] for r in totals[k]] != ["validation", "no-write"]:
            raise ValueError("missing frozen teacher comparison")
        elapsed += float(m["elapsed_seconds"])
        rss = max(rss, int(m["peak_rss_kib"]))
        rows = analyze(data[k], expected[k], tuple(int(r["teacher2"]) for r in totals[k]))
        summary.extend(dict(arm=k[0], seed=k[1], **r) for r in rows)
        print(*k, "second", rows[0]["on"], rows[0]["off"], "paired", rows[0]["correct"],
              "donor", [r["donor"] for r in rows[::3]], "trace at 13", rows[3]["trace"])
    print("seconds", elapsed, "peak KiB", rss)
    return summary


def report(directory, reference):
    summary = audit(directory, reference)
    if read(directory / "summary.tsv") != [{k: str(v) for k, v in r.items()} for r in summary]:
        raise ValueError("inconsistent summary")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "direct-binding-blocks-replay")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--models", type=Path)
    group.add_argument("--report", type=Path)
    group.add_argument("--combined", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.combined:
        passes = []
        for seed in range(14701, 14704):
            sub = Path() if seed == 14701 else Path(str(seed))
            rows = report(args.combined / sub, args.reference / sub)
            expected = {"gate27", "mixed"}
            if seed == 14701:
                expected.update({"gate54", "gate108", "brook27", "brook54", "brook108"})
            if {r["arm"] for r in rows} != expected or any(int(r["seed"]) != seed for r in rows):
                raise ValueError("unexpected set of validation models")
            [r] = [r for r in rows if r["position"] == "all" and r["after"] == "13" and r["arm"] == "gate27"]
            passes.append(r["correct"] >= 24 and 3*r["donor"] >= 2*r["correct"])
        print("strong transfer", all(passes))
        return
    if args.report:
        return report(args.report, args.reference)
    directory = Path(tempfile.mkdtemp(prefix="nerva-second-"))
    print(directory, flush=True)
    run(directory, args.reference, args.models, args.jobs, "--exchange-second")
    write(directory / "summary.tsv", audit(directory, args.reference))


if __name__ == "__main__":
    main()
