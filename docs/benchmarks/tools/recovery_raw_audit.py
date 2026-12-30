"""Independent primary-score audit. Only Python's standard library and the gzip archives.

Reconstruct the stimuli by cyclic matchings, encode the two-character
successes in bitsets, and recompute the primary estimates with integer
thresholds and rational differences. No study generator or scorer is imported.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path

GRID = (0, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512)
WORLDS = ("12", "21")


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rank(seed, label, values):
    scores = (sha256(f"retention/{seed}/{label}/{i}".encode()).hexdigest()
              for i in range(len(values)))
    return [v for _, v in sorted(zip(scores, values, strict=True))]


def pairs(pool, rounds):
    """Fixed pivot, all other entries taken modulo the odd circle length."""
    n = len(pool) - 1
    for r in rounds:
        for i in range(len(pool)//2):
            x = pool[0] if not i else pool[1 + (i-1-r) % n]
            y = pool[1 + (n-1-i-r) % n]
            yield x, y
            yield y, x


def rosters(seed, domain, split):
    letters = rank(seed, "letters", "ABCDEFGH")
    known = [a+b for a, b in pairs(letters, (2, 3) if domain == "B" else (0, 1))]
    held = [a+b for a, b in pairs(letters, (5,) if split == "test" else (4,))]
    return known, held


def programs(seed, domain, split, variables):
    """Yield prompt, task and two opposite worlds' target digits in wire order."""
    known, held = rosters(seed, domain, split)
    fact = rank(seed, "facts/" + ("B" if domain == "B" else "A"), "12")
    order = rank(seed, "pair-order", known)
    direct = pairs(order, (12,) if split == "valid" else (13, 14))
    marker = "?!" if seed % 2 else "!?"
    swapped = (seed % 4 >= 2) != (domain == "new")
    symbols = "XY" if domain == "B" else "ST" if swapped else "MN"
    for fresh, rows in ((False, direct), (True, pairs(held, range(7)))):
        for x, y in rows:
            alias = next(v for v in rank(seed, x+y, held if fresh else known) if v not in (x, y))
            for kind in (("T", "_") if fresh else ("F", "R", "_")):
                for a, b, name in product(symbols, symbols, (x, y)):
                    ask = alias if kind == "_" else name
                    suffix = marker[int(kind != "F")]
                    if variables:
                        link = f"{alias}={name}|" if kind == "_" else ""
                        prompt = f"{x}={a}|{y}={b}|{link}{ask}{suffix}"
                    else:
                        link = f"{alias}={name}|" if kind == "_" else ""
                        prompt = f"{link}{x}{a}|{y}{b}{suffix}{ask}"
                    if kind == "F":
                        digits = fact[known.index(name)//8] * 2
                    else:
                        index = symbols.index(a if name == x else b)
                        digits = ("11", "22")[index] if domain == "B" else WORLDS[index]
                    yield prompt, kind, digits


@dataclass(frozen=True)
class Key:
    digest: str
    width: int
    targets: dict


@lru_cache(maxsize=12)
def build(seed, domain, split, variables):
    stimuli = list(programs(seed, domain, split, variables))
    wire = "".join(q + "\t2\n" for q, _, _ in stimuli).encode("ascii")
    targets = {t:[(i, digits) for i, (_, kind, digits) in enumerate(stimuli) if kind == t]
               for t in ("F", "R", "T")}
    return Key(sha256(wire).hexdigest(), len(stimuli)*2, targets)


def control_key(seed, variables):
    a = build(seed, "A", "test", variables)
    if variables:
        return a.digest, a.width
    queries = (q for d in ("A", "B") for q, _, _ in programs(seed, d, "test", False))
    digest = sha256("".join(q + "\t2\n" for q in queries).encode("ascii")).hexdigest()
    return digest, a.width + build(seed, "B", "test", False).width


def successes(outputs, targets):
    """Bits 0..15 encode the two worlds interleaved within each 8-prompt block."""
    mask = 0
    for j, (i, digits) in enumerate(targets):
        for k, raw in enumerate(outputs):
            if raw[2*i:2*i+2] == digits[k] + ".":
                mask |= 1 << (2*j+k)
    return mask


def complete(mask):
    return sum(((mask >> shift) & 65535) == 65535 for shift in range(0, mask.bit_length(), 16))


def enough(mask, total):
    return mask.bit_count()*10 >= 9*total and complete(mask)*64 >= total


def time(curve):
    require(len(curve) == len(GRID), "irregular curve length")
    for j, (a, b) in enumerate(zip(curve, curve[1:])):
        if enough(a, 896) and enough(b, 896):
            return 24*GRID[j], True
    return 9216, False


def retention(before, after):
    if not before["F"] or not before["R"]:
        return None
    def retained(t):
        return Fraction((before[t] & after[t]).bit_count(), before[t].bit_count())
    return retained("R") - retained("F")


def decode(key, sample, epoch):
    require(len(sample) == 2, "need two worlds")
    for obs in sample:
        require(obs["questions"] == key.digest and obs["epoch"] == epoch
                and len(obs["outputs"]) == key.width, "unmatched queries or observation epoch")
    raw = [v["outputs"] for v in sample]
    return {t:successes(raw, v) for t, v in key.targets.items()}


def eligibility(a, ab, b, test):
    acquired = all(enough(a[k], 896 if k == "T" else 256) for k in a)
    learned = all(b[k].bit_count()*20 >= 17*(896 if k == "T" else 256) for k in b)
    lost = (enough(a["T"], 896) and not enough(ab["T"], 896)
            and 5*(complete(a["T"]) - complete(ab["T"])) >= 56)
    return dict(acquired=acquired, learned_b=learned and complete(b["T"])*10 >= 56,
                lost=lost, transfer=enough(test["T"], 896))


def certification(seed, trial, summary, replay, variables, second=None):
    """No pooling or disclosure of interim effects. Compare each start directly."""
    require(summary["seed"] == seed, "changed assignment order")
    arms = {"AB": trial}
    if variables:
        arms["AB16"] = second

    def samples(data, branch, domain, split, j):
        observations = []
        for m, branches in zip(WORLDS, data, strict=True):
            stage = branches[branch]
            w = stage["world"]
            require(w["seed"] == seed and w["mapping"] == m, "wrong world")
            values = stage["observations"][domain+"/"+split]
            require(len(values) == (17 if split == "valid" else 2), "missing endpoints")
            obs = values[j]
            require(obs["sha256"] == stage["exports"][j], "wrong model identity")
            observations.append(obs)
        return observations

    def panel(data, branch, domain, split, j):
        key = build(seed, domain, split, variables)
        values = samples(data, branch, domain, split, j)
        return decode(key, values, j if j >= 0 else 16)

    known = panel(trial, "A", "A", "test", -1)
    baseline = panel(trial, "A", "A", "valid", -1)
    a = samples(trial, "A", "A", "test", -1)
    expected, width = control_key(seed, variables)
    for name, data in arms.items():
        saved = summary if name == "AB" else summary["longer"]
        for m, before, ref in zip(WORLDS, a, samples(data, "AB", "A", "test", 0), strict=True):
            control = replay[seed, m, name]
            require(control["questions"] == expected and len(control["outputs"]) == width
                    and before["sha256"] == ref["sha256"] == control["sha256"]
                    and before["outputs"] == ref["outputs"] == control["outputs"][:len(ref["outputs"])],
                    "no-update control or parent differs")
        after = panel(data, "AB", "A", "test", -1)
        flags = eligibility(baseline, panel(data, "AB", "A", "valid", -1),
                            panel(data, "AB", "B", "valid", -1), after)
        require(flags == saved["eligible"], "different eligibility or transfer flags")
        effect = retention(known, after)
        reported = saved["d1"]["items"]
        require((reported is None and effect is None) or
                (reported is not None and effect is not None and
                 isclose(float(effect), reported, abs_tol=1e-14, rel_tol=0)),
                "different item retention contrast")
    by_source = {}
    for branch in ("AB", "priorB", "onlyB", "fresh"):
        waits = {}
        for form in ("unseen", "untrained"):
            name = branch+"-early-"+form
            domain = "new" if form == "untrained" else "A"
            curve = [panel(trial, name, domain, "valid", j)["T"] for j in range(len(GRID))]
            waits[form], observed = time(curve)
            result = summary["short"][branch][form]
            require(result["examples"] == waits[form] and result["observed"] is observed
                    and result["exposures"] == [24*t for t in GRID], "different learning time")
        by_source[branch] = waits["untrained"] - waits["unseen"]
        require(by_source[branch] == summary["d2"]["by_source"][branch]["wait"],
                "different waiting-time contrast")
    require(by_source["AB"]-by_source["priorB"] == summary["d2"]["wait"],
            "different history-adjusted savings")


def check(folder, summaries, start, variables=False):
    key = "assign" if variables else "study"
    main = read(folder / f"{key}-{start}.json.gz")
    bundle = read(summaries / f"summary-{start}.json.gz")
    required = ({"assign", "longer", "frozen"} if variables else
                {f"{tag}-{start}.json.gz" for tag in ("study", "probes", "checks")})
    require(set(bundle["inputs"]) == required, "missing or unexpected input")
    for tag, checksum in bundle["inputs"].items():
        if variables:
            tag = f"{tag}-{start}.json.gz"
        require(Path(tag).name == tag and sha256((folder/tag).read_bytes()).hexdigest() == checksum,
                "changed source archive")
    if variables:
        extra = read(folder / f"longer-{start}.json.gz")
        data = read(folder / f"frozen-{start}.json.gz")
        neutral = {(row["seed"], row["mapping"], arm):row["responses"]["drive/"+arm]
                   for row in data["rows"] for arm in ("AB", "AB16")}
    else:
        data = read(folder / f"checks-{start}.json.gz")
        neutral = {(r["world"]["seed"], r["world"]["mapping"], "AB"):
                   r["observations"]["A"]["no-learning"] for r in data["records"]
                   if r["kind"] == "retrieval"}
    seeds = [18704] if variables and start == 18704 else list(range(start, start+3))
    require(main["seeds"] == seeds and len(main["runs"]) == 2*len(seeds), "missing training arms")
    for i, (seed, row) in enumerate(zip(seeds, bundle["results"], strict=True)):
        interval = slice(2*i, 2*i+2)
        certification(seed, main["runs"][interval], row, neutral, variables,
                      extra["runs"][interval] if variables else None)
    return seeds


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--summaries", type=Path)
    parser.add_argument("--variables", action="store_true")
    parser.add_argument("--starts", type=int, nargs="+")
    args = parser.parse_args()
    first = 18720 if args.variables else 18440
    all_starts = range(first, first+24, 3)
    starts = args.starts or all_starts
    if len(set(starts)) != len(starts) or not (
            set(starts) <= set(all_starts) or args.variables and starts == [18704]):
        parser.error("unassigned blocks or mixed cohorts")
    for start in starts:
        print("verified independent estimates", check(args.folder, args.summaries or args.folder,
                                                        start, args.variables), flush=True)


if __name__ == "__main__":
    main()
