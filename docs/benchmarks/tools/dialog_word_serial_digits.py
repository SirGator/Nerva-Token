"""Learn the order of four digits after a fixed delay with matched swapped and changed content."""

from collections import Counter, defaultdict
from itertools import product

import dialog_word_serial_tempo as t

w, b = t.w, t.b
SYMBOLS = "0123456789?."
SEEDS = range(17111, 17115)
ARMS = ("plain", "swap", "value")
BATCH = 32
EPOCHS = 4
UPDATES = 1500
WAIT = 8
ORDERS = {"swap": (0, 1, 2, 3), "value": (0, 2, 1, 3)}


def panel(seed):
    groups = {"train": [], "novel": []}
    for x in range(10000):
        digits = f"{x:04d}"
        key = "novel" if sum(map(int, digits)) % 5 == seed % 5 else "train"
        groups[key].append((w.Case(digits + "?", digits + "."),))
    return groups


def variations(digits, k):
    left = digits[:k]
    right = digits[k + 2 :]
    pair = digits[k : k + 2]
    shift = "".join(str((int(i) + 5) % 10) for i in pair)
    if pair == pair[::-1] or pair[::-1] == shift:
        bodies = (pair, shift, shift, pair)
    else:
        bodies = (pair, pair[::-1], shift, shift[::-1])
    return tuple(left + x + right for x in bodies)


def blocks(groups, k):
    known = {q.answer[:-1]: q for (q,) in groups["train"]}
    used = set()
    out = []
    for digits in known:
        if digits in used:
            continue
        variants = variations(digits, k)
        used.update(variants)
        group = tuple(known[z] for z in variants)
        out.append(group)
        if len(set(variants)) == 4:
            out.append(group)
    if len(used) != 8000 or len(out) != 4000:
        raise ValueError("unbalanced digit orbits")
    return out


def batches(groups, seed):
    plans = [blocks(groups, k) for k in range(3)]
    result = []
    for i in range(EPOCHS):
        for k, quads in enumerate(plans):
            result.extend(b.batches_for(quads, seed, f"digits/{i}/{k}", 500, BATCH))
    return result


def settings(seed, arm):
    args = w.recipe(seed, EPOCHS, batch=BATCH, core=32, degree=24, ticks=1, alphabet=SYMBOLS)
    args += ["--response-wait", str(WAIT), "--output-wait", "2"]
    if arm != "plain":
        args += [
            "--contrast-prefix",
            "4",
            "1",
            "1",
            "--contrast-loss",
            "assignment",
            "--contrast-order",
            ",".join(map(str, ORDERS[arm])),
        ]
    return args


def one(root, engine, arm, seed):
    groups = panel(seed)
    return b.run_graph(
        root, engine, arm, seed, groups, batches(groups, seed), settings(seed, arm), EPOCHS, SYMBOLS
    )


def score(groups, outputs):
    counts = Counter()
    by_set = defaultdict(list)
    for (q,) in groups:
        digits = q.answer[:-1]
        answer = outputs[q.prompt]
        right = q.answer == answer
        counts["n"] += 1
        counts["correct"] += right
        if len(set(digits)) < 4:
            counts["repeats_n"] += 1
            counts["repeats"] += right
        else:
            counts["distinct"] += right
            for k, wanted in enumerate(digits):
                if answer[k] != wanted:
                    # Only the first error has an intact prefix. Four distinct
                    # digits give one source position per emitted digit.
                    counts["first_error", k] += 1
                    counts["source", k, digits.find(answer[k])] += 1
                    break
        by_set["".join(sorted(digits))].append(right)
        for k in range(4):
            counts["prefix", k + 1] += digits[: k + 1] == answer[: k + 1]
        for k in range(3):
            if digits[k] < digits[k + 1]:
                opposite = digits[:k] + digits[k : k + 2][::-1] + digits[k + 2 :]
                other = outputs[opposite + "?"]
                counts["swaps"] += 1
                counts["switch"] += right and other == opposite + "."
                counts["unchanged"] += answer == other
    counts["sets"] = len(by_set)
    counts["full"] = sum(all(v) for v in by_set.values())
    counts["nontrivial"] = sum(len(v) > 1 and all(v) for v in by_set.values())
    return counts


def curve(rows, arm):
    last = 0
    for row in rows:
        stop = int(row["update"])
        phase = "Development" if stop <= 1500 else "Consolidation" if stop <= 3000 else "FineTuning"
        if (
            row["phase"] != phase
            or int(row["targets"]) != 160 * stop
            or not last < stop
            or int(row["transitions"]) != 288 * stop
            or (arm != "plain" and int(row["interval_mass"]) != 192 * (stop - last))
        ):
            raise ValueError("bad regular or contrast exposure")
        last = stop
    if last != 6000:
        raise ValueError("training ended early")


def observe(run, groups):
    queries = b.questions(groups)
    stages = []
    for obs in run["observations"]:
        outputs = w.decode(obs, queries, SYMBOLS)
        result = score(groups["novel"], outputs)
        result["known"] = score(groups["train"], outputs)["correct"]
        stages.append(result)
    return stages


def verify(data):
    if data["version"] != 1:
        raise ValueError("unknown archive")
    rows = {a: [] for a in ARMS}
    for (seed, arm), run in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        if arm == ARMS[0]:
            groups = panel(seed)
            plan = batches(groups, seed)
        b.check_run(data, run, arm, seed, plan, settings(seed, arm), EPOCHS, groups, SYMBOLS)
        curve(run["curve"], arm)
        rows[arm].append(observe(run, groups))
    return rows


def goals(rows):
    v = [c["correct"] for c in rows]
    return (
        len(v) == 4
        and sum(v) >= 7200
        and sum(x >= 1600 for x in v) >= 3
        and sum(c["known"] for c in rows) >= 30400
    )


def compare(final):
    gain = [a["correct"] - c["correct"] for a, c in zip(final["swap"], final["value"], strict=True)]
    loss = sum(
        c["correct"] - a["correct"] for a, c in zip(final["swap"], final["plain"], strict=True)
    )
    return (
        gain,
        loss,
        len(gain) == 4 and sum(gain) >= 800 and sum(x > 0 for x in gain) >= 3 and loss <= 400,
    )


def describe(arm, results):
    last = [v[-1] for v in results]
    z = sum(last, Counter())
    print(arm, "individual", *[r["correct"] for r in last])
    print(arm, "correct", *[sum(g, Counter())["correct"] for g in zip(*results, strict=True)])
    print(
        arm,
        "known repeats full swaps unchanged",
        *[
            z[k]
            for k in (
                "known",
                "repeats",
                "repeats_n",
                "full",
                "sets",
                "switch",
                "swaps",
                "unchanged",
            )
        ],
    )
    print(arm, "prefix", *[z["prefix", j + 1] for j in range(4)], "goal", goals(last))
    print(arm, "distinct and nontrivial sets", z["distinct"], z["nontrivial"])
    for k in range(4):
        print(
            arm,
            "first error and sources 1..4,other",
            k + 1,
            z["first_error", k],
            *[z["source", k, r] for r in (0, 1, 2, 3, -1)],
        )
    return last


def report(data):
    rows = verify(data)
    final = {a: describe(a, r) for a, r in rows.items()}
    print("benefit", compare(final))
    w.costs(data["runs"])


if __name__ == "__main__":
    t.main(report, arms=ARMS, seeds=SEEDS, run=one)
