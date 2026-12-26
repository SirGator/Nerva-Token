"""Audit H70-J continuous retrieval across four filler sequences per graph."""

from h70_read_report import read_design, run_report
from h70_update_report import DELAYS, HEADER, TRIALS

COHORTS = {"test": (range(2001, 2011), (2101, 2103, 2107, 2109))}
ARMS = ("Open", "Query", "Prefix", "Both", "LiveOpen", "Live", "LiveInstant", "LiveReset", "LiveErased")


def read(paths):
    # LiveErased retains activity and transmission state, so only the common
    # zero-delay check applies. Its paired updates can still be correct.
    return read_design(paths, COHORTS, ARMS)


def decisions(rows, seed, fillers):
    def gain(arm, control, min_points, delay=64):
        delta = sum(rows[seed, f, delay, arm]["before_and_after"]
                    - rows[seed, f, delay, control]["before_and_after"] for f in fillers)
        return 100 * delta >= min_points * len(fillers) * TRIALS

    benefit = (gain("Live", "LiveOpen", 5)
               and all(gain("Live", "LiveOpen", -5, d) for d in (0, 16)))
    prefix = gain("Prefix", "Open", 2) and gain("Both", "Query", 2)
    history = all(gain("Live", control, 2) for control in ("LiveReset", "LiveInstant"))
    return dict(benefit=benefit, prefix=prefix, history=history, trace=gain("Live", "LiveErased", 10))


def main():
    run_report(__doc__, read, COHORTS, ARMS, decisions)


if __name__ == "__main__":
    main()
