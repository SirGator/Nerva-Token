"""Compare archived answers against all eight projections onto syllable positions.

The signatures never enter training, inference, or scoring of the primary outcomes.
"""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_word_foils as x

PATTERNS = ("-", "1", "2", "12", "3", "13", "23", "123")


def distances(names, y):
    """Hamming errors across the full pair panel for each hypothetical shortcut."""
    if len(set(names)) != len(names) or not names or any(len(k) != 6 for k in names):
        raise ValueError("need distinct three-syllable names")
    same, different = Counter(), Counter()
    for a, c in product(names, repeat=2):
        delta = sum(1 << j for j in x.distance(a, c))
        for animal, value in x.z.CATEGORY.items():
            reply = y[x.h.hint(a, c, animal).prompt]
            same[delta] += reply != value
            different[delta] += reply != x.z.UNKNOWN
    return {
        key: sum((different if delta & mask else same)[delta] for delta in range(8))
        for mask, key in enumerate(PATTERNS)
    }


def bag(word):
    return tuple(sorted(word[i : i + 2].lower() for i in range(0, len(word), 2)))


def order_effects(names, y, specific):
    """Count anchors on which a minimal pair elicits the same answer.

    One anchor here is one (name, animal) history. Even one unchanged
    answer suffices to rule out complete success for this history.
    """
    out = Counter()
    for a in names:
        for i, v in x.z.CATEGORY.items():
            reply = y[x.h.hint(a, a, i).prompt]
            unchanged = set()
            for b in names:
                seen = y[x.h.hint(a, b, i).prompt]
                same_bag = bag(a) == bag(b)
                target = v if same_bag and a[:2] == b[:2] else x.z.UNKNOWN
                out["suffix_error"] += seen != target
                if b == a:
                    continue
                delta = x.distance(a, b)
                if len(delta) == 1 and seen == reply:
                    unchanged.add("blind" + str(1 + delta[0]))
                if same_bag:
                    out["order_n"] += 1
                    out["order_bad"] += seen != x.z.UNKNOWN
                    out["order_last_two_bad"] += a[:2] == b[:2] and seen != x.z.UNKNOWN
                    if seen == reply:
                        unchanged.add("blind_order")
            out.update(unchanged)
    # See Dynamics.MinimalPairs.complete_add_unresponsive_le in NERVA_Math.
    for k in ("blind1", "blind2", "blind3", "blind_order"):
        assert specific + out[k] <= 2 * len(names)
    return out


def describe(data):
    for arm in x.ARMS:
        sig = []
        for seed in x.SEEDS:
            index = (seed - x.SEEDS.start) * len(x.ARMS) + x.ARMS.index(arm)
            run = data["runs"][index]
            assert (run["arm"], run["seed"]) == (arm, seed)
            _, _, code, _ = x.prepare(seed, arm)
            y = x.t.decode(run["observations"][-1], code, x.panel(seed, True), data["engine"], 2)
            dist = distances(x.names(seed), y)
            sig.append(dist)
            print(seed, arm, *dist.values())
        n = 2 * 96**2
        for key in PATTERNS:
            print(
                arm,
                key,
                "exact",
                sum(row[key] == 0 for row in sig),
                "within-18",
                sum(row[key] <= 18 for row in sig),
                "errors",
                sum(row[key] for row in sig),
                "/",
                n * len(sig),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    describe(x.r.read(args.archive))
