"""Paired comparisons. A score of None denotes an empty risk set."""
from dataclasses import dataclass
from math import isfinite


def ratio(part, total):
    if not 0 <= part <= total:
        raise ValueError("invalid subset")
    return part / total if total else None


@dataclass(frozen=True)
class Transitions:
    retained: int
    lost: int
    gained: int
    missed: int

    @property
    def before(self):
        return self.retained + self.lost

    @property
    def after(self):
        return self.retained + self.gained

    @property
    def retention(self):
        return ratio(self.retained, self.before)

    @property
    def total(self):
        return self.before + self.gained + self.missed


def transitions(before, after, *, restrict=None):
    """Match by ID, even when the presentation order changes."""
    if before.keys() != after.keys():
        raise ValueError("unmatched cases")
    ids = before.keys() if restrict is None else set(restrict)
    if not ids <= before.keys():
        raise ValueError("unknown case")
    counts = [0] * 4
    for key in ids:
        a, b = before[key], after[key]
        if type(a) is not bool or type(b) is not bool:
            raise ValueError("need a binary decision per ID")
        counts[3 - 2 * a - b] += 1
    return Transitions(*counts)


def recovery(before, after, treated):
    """Partition treated successes by status before and after new training."""
    if after.keys() != treated.keys() or any(type(v) is not bool for v in treated.values()):
        raise ValueError("unmatched treatment")
    return transitions(before, after, restrict=[k for k, v in treated.items() if v])


def grouped(records, expected):
    """Collapse all responses of a contrast group, including both worlds."""
    result = {}
    seen = set()
    for key, group, hit in records:
        if key in seen or type(hit) is not bool:
            raise ValueError("duplicate or invalid response")
        seen.add(key)
        result.setdefault(group, []).append(hit)
    if expected < 1 or any(len(row) != expected for row in result.values()):
        raise ValueError("incomplete group")
    return {k: all(row) for k, row in result.items()}


def time_to_goal(points, target, streak=2):
    """Time at the beginning of a confirmed streak or last observable start."""
    if (streak < 1 or len(points) < streak or not 0 < target <= 1
            or points[0][0] != 0
            or any(t >= u for (t, _), (u, _) in zip(points, points[1:]))
            or any(not isfinite(t) or not 0 <= y <= 1 for t, y in points)):
        raise ValueError("invalid curve or success criterion")
    for start in range(len(points) - streak + 1):
        if all(y >= target for _, y in points[start:start + streak]):
            return points[start][0], True
    return points[-streak][0], False


def area(points):
    """Time-normalized trapezoid area for an observed learning or dose curve."""
    if (len(points) < 2 or any(not isfinite(x) or not 0 <= y <= 1 for x, y in points)
            or any(a >= b for (a, _), (b, _) in zip(points, points[1:]))):
        raise ValueError("invalid curve")
    return sum((b - a) * (y + z) / 2 for (a, y), (b, z) in zip(points, points[1:])) / (
        points[-1][0] - points[0][0]
    )
