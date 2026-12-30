"""Descriptive within-ID paths across B and repeated A/B lessons."""
from itertools import product

from .metrics import area, ratio, transitions


def persistence(examples, panels):
    """Distinguish end point hits from hits at every observed time, conditional on initial success."""
    if len(examples) != len(panels) or not examples or examples[0] != 0:
        raise ValueError("unmatched or missing time grid")
    # Also validate the clock when there are no initially correct cases.
    area([(t, 0) for t in examples])
    start = panels[0]
    scores = [transitions(start, y) for y in panels]
    initial = scores[0].before
    continuous = {k for k, hit in start.items() if hit}
    always = []
    for panel in panels:
        continuous = {k for k in continuous if panel[k]}
        always.append(len(continuous))
    retained = [s.retained for s in scores]
    result = dict(initial=initial, count=len(start), retained=retained, uninterrupted=always,
                  end=ratio(retained[-1], initial), every=ratio(always[-1], initial),
                  regained=ratio(retained[-1]-always[-1], initial),
                  minimum=ratio(min(retained), initial), first_minimum=None,
                  auc=None, uninterrupted_auc=None)
    if initial:
        result["first_minimum"] = examples[retained.index(min(retained))]
        for key, counts in (("auc", retained), ("uninterrupted_auc", always)):
            result[key] = area([(t, r/initial) for t, r in zip(examples, counts, strict=True)])
    return result


def four_points(first, second, third, fourth):
    """Keep the exact truth table. A path is ordered by measurement, not dictionary order."""
    for x in (second, third, fourth):
        transitions(first, x)
    counts = {"".join(bits): 0 for bits in product("01", repeat=4)}
    for k in first:
        code = "".join("1" if panel[k] else "0" for panel in (first, second, third, fourth))
        counts[code] += 1
    return counts


def events(counts):
    """All fractions use the denominator named in the key, including any previous loss."""
    if (set(counts) != {f"{i:04b}" for i in range(16)}
            or any(type(n) is not int or n < 0 for n in counts.values())):
        raise ValueError("incomplete or invalid four-point histogram")

    def number(pattern):
        return sum(n for code, n in counts.items()
                   if all(bit == "-" or bit == value for bit, value in zip(pattern, code, strict=True)))

    def fraction(target, given):
        n = number(target)
        d = number(given)
        return dict(numerator=n, denominator=d, rate=ratio(n, d))

    return dict(persistent_given_first=fraction("1111", "1---"),
                final_given_first=fraction("1--1", "1---"),
                third_given_loss=fraction("101-", "10--"),
                third_and_final_given_loss=fraction("1011", "10--"),
                final_given_return=fraction("1011", "101-"),
                final_given_second=fraction("-1-1", "-1--"),
                third_given_second=fraction("-11-", "-1--"),
                final_given_second_lost=fraction("-101", "-10-"),
                first_success_at_end=fraction("0001", "000-"))
