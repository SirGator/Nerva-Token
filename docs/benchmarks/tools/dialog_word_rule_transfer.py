"""Transfer cellular state across instructions after identical dialogue prefixes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_delay_transfer as paths
import dialog_word_standing_rule_check as check

s, r = check.s, check.r
w, d = s.w, s.d
AGE = 15
CUTS = ("traces", "cells", "empty")
TIMES = (0, 1, 3)
MASKS = range(16)


def matched(seed):
    return [x for x in s.episodes(seed, (AGE,)) if x[0] == ("same", AGE)]


def encoded(items, at, wait):
    # Replay the shared targets only for counterfactual diagnosis.
    # An intact prefix must already have produced them on both branches.
    if any(a != b for a, b in items[:-1]) or items[-1][0] == items[-1][1]:
        raise ValueError("nonneutral prefix or ambiguous probe")
    common = "".join(word + "?" + word[0] + "." for word in items[:-1])
    question = items[-1] + "?"
    if not 0 <= at <= len(question):
        raise ValueError("cut outside probe")
    prefix = common + question[:at]
    fields = [x.encode().hex() for x in ("1" + prefix, "2" + prefix, question[at:])]
    fields.append(str(wait))
    if wait and common:
        gaps = ",".join(f"{i}:{wait}" for i in range(4, len(common) + 1, 5))
        fields.extend([gaps, gaps])
    return "\t".join(fields) + "\n"


def timing(run):
    args = run["settings"]
    ticks, wait = int(args[5]), int(args[args.index("--response-wait") + 1])
    return ticks * (5 * AGE + 4) + (AGE + 1) * wait, wait


def panel(run):
    _, wait = timing(run)
    return "".join(
        encoded(items, at, wait) for (_, items), at in product(matched(run["seed"]), TIMES)
    )


def measure(run, root, binary):
    pairs = matched(run["seed"])
    lesions = {cut: s.probe(run, root, binary, pairs, cut) for cut in CUTS}
    clock, _ = timing(run)

    def pack(stream):
        data = bytearray()
        for (_, _, mask), line in zip(product(pairs, TIMES, MASKS), stream, strict=True):
            step, part, *scores = line.split()
            if (int(step), int(part)) != (clock, mask):
                raise ValueError("unexpected intervention clock")
            data.append(paths.y.x.winner(paths.y.x.finite(list(map(float, scores)))))
        return bytes(data)

    path = root / run["arm"] / str(run["seed"]) / "model.nvt"
    transfer = d.paths.replay([binary, "transfer", path], panel(run), pack)
    return {
        "seed": run["seed"],
        "arm": run["arm"],
        "sha256": run["final"],
        "lesions": lesions,
        "transfer": transfer,
    }


def selected(source):
    for (seed, k), v in zip(product(check.SEEDS, check.ARMS), source["runs"], strict=True):
        if (v["seed"], v["arm"]) != (seed, k):
            raise ValueError("wrong independent graph")
        if k in (check.PRIMARY, check.FIXED, check.STATIC):
            yield v


def grouped(source, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(measure, v, root, binary) for v in selected(source)]
        return {"engine": w.engines.digest(binary), "runs": [f.result() for f in fs]}


def judges(values, word):
    if len(values) != 16 or any(i >= len(w.SYMBOLS) for i in values):
        raise ValueError("wrong mask sweep")
    if w.SYMBOLS[values[0]] + w.SYMBOLS[values[-1]] != word:
        return Counter()
    c = Counter(eligible=1)
    for bit, label in enumerate(paths.GROUPS):
        flag = 1 << bit
        c[label] = int(all(values[i] == values[15 if i & flag else 0] for i in MASKS))
        c[label + "-alone"] = int(values[flag] == values[15] and values[15 ^ flag] == values[0])
    c["mixed"] = int(not any(c[label] for label in paths.GROUPS))
    return c


def intact(run):
    rows = list(s.episodes(run["seed"]))
    return [
        (items, a) for k, items, a in s.recover(run, run["sequence"], rows) if k == ("same", AGE)
    ]


def scores(run, obs):
    if any(run[k] != obs[k] for k in ("seed", "arm")) or obs["sha256"] != run["final"]:
        raise ValueError("different source")
    free = intact(run)
    rows = matched(run["seed"])
    counts = Counter()
    donors = {at: Counter() for at in TIMES}
    for cut in CUTS:
        altered = list(s.recover(run, obs["lesions"][cut], rows, cut))
        for (items, replies), (_, names, branches) in zip(free, altered, strict=True):
            if items != names or any(
                a[:-1] != b[:-1] for a, b in zip(replies, branches, strict=True)
            ):
                raise ValueError("changed history before intervention")
            if cut == "empty" and branches[0][-1] != branches[1][-1]:
                raise ValueError("empty memory retains a decision")
        counts[cut] = s.outcomes(altered)["strict", AGE]
    raw = d.paths.unpack(obs["transfer"], paths.WIN, panel(run))
    for ((words, (left, right)), at), pred in zip(product(free, TIMES), raw, strict=True):
        # The two original runs must have the same correct responses before
        # the last question. The first and last masks must reproduce their
        # actual choices, even if those choices are wrong.
        targets = tuple(word[0] + "." for word in words[:-1])
        if left[:-1] != targets or right[:-1] != targets:
            continue
        if (w.SYMBOLS[pred[0]], w.SYMBOLS[pred[15]]) != (left[-1][0], right[-1][0]):
            raise ValueError("non-reproducing endpoints")
        if at == 0:
            counts["history"] += 1
        if left[-1] != words[-1][0] + "." or right[-1] != words[-1][1] + ".":
            continue
        donors[at].update(judges(pred, words[-1]))
    counts["intact"] = donors[0]["eligible"]
    return counts, donors


def describe(source, audit):
    cost = []
    groups = {}
    by = {}
    for run, obs in zip(selected(source), audit["runs"], strict=True):
        c, donors = scores(run, obs)
        k = run["arm"]
        groups.setdefault(k, Counter()).update(c)
        for t in TIMES:
            by.setdefault((k, t), Counter()).update(donors[t])
        cost.extend(o["costs"] for o in (*obs["lesions"].values(), obs["transfer"]))
    fields = ("eligible", *paths.GROUPS, "mixed", "input-alone", "internal-alone")
    print("history intact traces cells empty")
    for k, c in groups.items():
        print(k, *(c[l] for l in ("history", "intact", *CUTS)))
    print("cut", *fields)
    for (k, t), c in by.items():
        print(k, t, *(c[l] for l in fields))
    print("cost cpu KiB", sum(a["cpu_s"] for a in cost), max(a["peak_rss_kib"] for a in cost))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    base = r.read(v.archive.with_name("standing-rule-check.json.gz"))
    if v.root:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, grouped(base, v.root, v.binary, v.jobs))
    describe(base, r.read(v.archive))
