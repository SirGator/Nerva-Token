"""Reproduce the training-only selection, cold starts and separate word streams."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from direct_local_boundary import interval
from direct_local_stories import PREFIX, SWAPS, CONTROLS, graph, interventions, schedule, inspect
from direct_local_pairing import collect, read

ROOT = Path(__file__).resolve().parents[1] / "direct-local-onset"
DEV = range(16112, 16118)
TEST = range(16118, 16138)
EXPOSURES = ("1", "4", "8", "12", "24", "mix1", "mix2", "mix4", "early", "late")
ARMS = [f"{e}-{r}" for e, r in product(EXPOSURES, ("signed", "old"))]
MEASURES = ("single", "pair", "free", "given", "mixed")
SIZES = (8, 8, 256, 256, 256)


def commands(seeds, arms, selected=None):
    return [(*PREFIX, "onset", s, d, arm, *(("controls",) if arm == selected else ()))
            for s, d, arm in product(seeds, (0, 3), arms)]


def cold(row, order, held, steps=3):
    codes = [int(x, 16) for x in row["order"]]
    assert codes == order and len(row["events"]) == 4 * len(order)
    total = Counter()
    ticks = 0
    for i, code in enumerate(order):
        piece = row["events"][4*i:4*i+4]
        events = piece.rstrip("-")
        assert len(events) == 4 or events.endswith("l")
        duration = steps * (len(events) - events.endswith("l"))
        ticks += duration
        sample = dict(row, order=row["order"][i], events=events, ticks=duration)
        total.update(inspect(sample, [code], held, steps))
    assert ticks == int(row["ticks"])
    return total


def audit(row, held, steps=3):
    assert row["held"] == str(int(held))
    s = int(row["seed"])
    order = schedule(s, 940000, 8)
    codes = (list(range(8)), list(range(8, 16)), order,
             [8+n for n in order], schedule(s, 930000))
    scores = Counter()
    for i, (name, expected) in enumerate(zip(MEASURES, codes)):
        sample = {k: row[name+"_"+k] for k in ("order", "events", "ticks")}
        sample.update(seed=s, shift=row["shift"])
        score = (cold if i < 2 else inspect)(sample, expected, held, steps)
        scores[name] = score["correct"]
        scores["ties"] += score["ties"]
        for key in ("modal", "early_first", "verb", "early_second", "end"):
            scores[name, key] = score[key]
        if i >= 2:
            index = expected[0] % 8
            prefix = "single" if expected[0] < 8 else "pair"
            onset = row[prefix+"_events"][index*4:index*4+4].rstrip("-")
            assert sample["events"].startswith(onset)
    return scores


def load(root, seeds, arms, selected=None, jobs=None, build=commands, duration=None):
    tasks = build(seeds, arms, selected)
    if jobs:
        collect(root, tasks, jobs)
    rows = read(root, tasks)
    signs = {s: {} for s in seeds}
    data = {}
    for seed, shift, plan in product(seeds, (0, 3), arms):
        links = {}
        labels = (plan, "random", *CONTROLS) if plan == selected else (plan,)
        for arm in labels:
            row = next(rows)
            key = arm, seed, shift
            assert key == (row["arm"], int(row["seed"]), int(row["shift"])) and key not in data
            links[arm] = graph(row, signs[seed], width=21)
            data[key] = audit(row, selected is not None, duration(plan) if duration else 3)
        if plan == selected:
            assert links[plan] == links["no-write"]
            assert {k: v[2] for k, v in links[plan].items()} == {
                k: v[2] for k, v in links["random"].items()}
            interventions(links, plan)
    assert next(rows, None) is None
    return data


def summary(data, seeds, arm):
    total = Counter()
    perfect = 0
    for s in seeds:
        pair = data[arm, s, 0] + data[arm, s, 3]
        perfect += all(pair[k] == 2*n for k, n in zip(MEASURES[:4], SIZES))
        total.update(pair)
    scaled = [total[k] * (256//n) for k, n in zip(MEASURES[:4], SIZES)]
    print(arm, *(total[k] for k in MEASURES), perfect, total["ties"],
          min(scaled) >= 0.95 * len(seeds) * 512)
    return min(scaled), sum(scaled), perfect


def selection(root, jobs=None):
    data = load(root / "screen", DEV, ARMS, jobs=jobs)
    def score(a):
        e, r = a.split("-")
        return (*summary(data, DEV, a), e.isdigit(), int(e) if e.isdigit() else 0, r == "signed")
    scores = {a: score(a) for a in ARMS}
    choice = max(sorted(ARMS), key=scores.get)
    print("choice", choice, scores[choice], flush=True)
    return choice


def confirmation(root, selected, jobs=None):
    arms = list(dict.fromkeys([selected, "24-signed", "24-old", "1-old"]))
    data = load(root / "test", TEST, arms, selected, jobs=jobs)
    for arm in [*arms, "random", *CONTROLS]:
        summary(data, TEST, arm)

    def compare(a, refs, metrics):
        def count(s, arm):
            return sum(data[arm, s, d][k] for k, d in product(metrics, (0, 3)))
        diff = [count(s, a) - mean(count(s, b) for b in refs) for s in TEST]
        size = 2 * sum(SIZES[MEASURES.index(k)] for k in metrics)
        wins = sum(d > 0 for d in diff)
        print(a, "-", refs[0], metrics, sum(diff), wins, interval(diff, size))
        return sum(diff), wins

    reference = ["24-" + selected.split("-")[1]]
    first, wins = compare(selected, reference, ["single"])
    free, _ = compare(selected, reference, ["free"])
    print("onset", first >= 32 and wins >= 14 and free >= -0.02*10240)
    old, wins = compare("24-old", ["24-signed"], ["mixed"])
    print("repeat", old >= 0.01 * 10240 and wins >= 14)
    for refs in (["random"], SWAPS, ["no-write"]):
        effect, wins = compare(selected, refs, ["free", "given"])
        print("control", refs[0], effect >= 512 and wins >= 14)
    for a in arms:
        for name in MEASURES:
            print(a, name, "modal early verb early end", *(sum(
                data[a, s, d][name, k] for s, d in product(TEST, (0, 3)))
                for k in ("modal", "early_first", "verb", "early_second", "end")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    jobs = args.jobs if args.collect else None
    print("arm single pair free given mixed perfect ties quality")
    pick = selection(base, jobs)
    confirmation(base, pick, jobs)
