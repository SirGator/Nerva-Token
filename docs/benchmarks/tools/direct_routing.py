"""Measure the effect of the fixed presynaptic transfer on the same book pool."""
from itertools import product
from statistics import mean

import direct_drive as drive

GRID = tuple(product((0, -1), (0, .5, 2, 8, 32, 128)))
BASE = (0, .5)


def plan(winner):
    if winner is None:
        return (14841,), GRID
    if winner not in GRID or winner == BASE:
        raise ValueError("unrecognized alternative")
    return (14842, 14843, 14844), (BASE, winner)


def name(seed, arm):
    return f"routing-{seed}-b{arm[0]:g}-g{arm[1]:g}"


def run(directory, books, export, jobs, winner):
    arms = [(s, name(s, a), ["--routing", *map(str, a), "--drive", *map(str, drive.BASE)])
            for s, a in product(*plan(winner))]
    drive.train(directory, books, export, jobs, arms)


def profile(r):
    return float(r["source_bias"]), float(r["source_gain"])


def assess(losses, hits, winner=None):
    seeds, arms = plan(winner)
    selected = winner or min((a for a in arms if a != BASE),
                             key=lambda a: (losses[14841, a], -hits[14841, a], a[1], abs(a[0])))
    gains = [losses[s, BASE] - losses[s, selected] for s in seeds]
    return selected, gains, min(gains) > 0 and mean(gains) >= .02


def audit(directory, winner=None):
    budgets = {}

    def check(key, rows):
        seed, arm = key
        for r in rows:
            if (drive.profile(r) != drive.BASE or profile(r) != arm
                    or budgets.setdefault(seed, r["weight_budget"]) != r["weight_budget"]
                    or (int(r["updates"]) == 0 and float(r["memory"]) != .3)):
                raise ValueError("routing comparison changed drive, weight budget or initial memory")

    return drive.audit_fixed(directory, winner, plan, profile, name, assess, check)


if __name__ == "__main__":
    drive.study_main(__doc__, "routing", run, audit)
