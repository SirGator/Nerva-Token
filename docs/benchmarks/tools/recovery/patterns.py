"""Descriptive counterfactual checks on a fixed set of item identities."""
from collections import Counter

from .estimates import change
from .metrics import ratio

WIDTH = 16


def matched_groups(before, after):
    """Count surviving items *only* inside initially complete groups."""
    if before.items.keys() != after.items.keys() or before.groups.keys() != after.groups.keys():
        raise ValueError("unmatched groups")
    initial = {k for k, v in before.groups.items() if v}
    counts = Counter({k:0 for k in initial})
    sizes = Counter()
    for key, hit in after.items.items():
        group = key[1:3]
        sizes[group] += 1
        if group in initial:
            if not before.items[key]:
                raise ValueError("inconsistent initial group")
            counts[group] += int(hit)
    if sizes != {k:WIDTH for k in before.groups}:
        raise ValueError("wrong number of counterfactuals")
    histogram = Counter(counts.values())
    n, hits = len(initial), sum(counts.values())
    complete = histogram[WIDTH]
    low, high = max(0, hits - (WIDTH-1)*n), hits//WIDTH
    if not low <= complete <= high or any(after.groups[g] != (counts[g]==WIDTH) for g in initial):
        raise ValueError("inconsistent survival counts")
    return dict(n=n, complete=complete, items=hits, low=low, high=high,
                rate=ratio(complete, n), item_rate=ratio(hits, n*WIDTH),
                distribution=[histogram[i] for i in range(WIDTH+1)])


def partners(key):
    """The low bit selects the referent, the other two choose its and its peer's cues."""
    world, left, right, index = key
    if world not in ("12", "21") or index not in range(8):
        raise ValueError("invalid case identity")
    i, j, side = index >> 2, (index >> 1) & 1, index & 1
    other = "12" if world == "21" else "21"
    return dict(
        relevant=(world, left, right, index ^ (4 >> side)),
        irrelevant=(world, left, right, index ^ (2 << side)),
        **{"switch" if i != j else "constant": (world, left, right, index ^ 1)},
        assignment=(other, left, right, index),
        order=(world, right, left, 4*j + 2*i + 1-side),
    )


def pair_scores(score):
    """A pair succeeds only if both complete answers are correct. Count each pair once."""
    pairs = {}
    for key, hit in score.items.items():
        for label, other in partners(key).items():
            if other not in score.items:
                raise ValueError("missing counterfactual")
            if key < other:
                pairs.setdefault(label, {})[key] = hit and score.items[other]
    return pairs


def pattern_changes(before, after):
    a, b = pair_scores(before), pair_scores(after)
    if a.keys() != b.keys():
        raise ValueError("changed pair types")
    return {k:change(a[k], b[k]) for k in a}
