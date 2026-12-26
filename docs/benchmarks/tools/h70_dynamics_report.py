"""Audit H70-I dynamics and evaluate each criterion per graph."""

from h70_read_report import read_design, run_report
from h70_update_report import DELAYS, HEADER, TRIALS

COHORTS = {"test": (range(1801, 1811), (1901, 1903, 1907, 1909))}
ARMS = ("A", "B", "C", "D", "E", "F", "G", "H", "Instant", "Erased")


def read(paths):
    return read_design(paths, COHORTS, ARMS)


def decisions(rows, seed, fillers):
    def gain(arm, control, min_points, delay=64):
        delta = sum(rows[seed, f, delay, arm]["before_and_after"]
                    - rows[seed, f, delay, control]["before_and_after"] for f in fillers)
        return 100 * delta >= min_points * len(fillers) * TRIALS

    benefit = (all(gain("H", arm, 5) for arm in ("A", "B"))
               and all(gain("H", "A", -5, d) for d in (0, 16)))
    return dict(benefit=benefit, history=gain("H", "Instant", 2),
                combination=all(gain("G", arm, 2) for arm in ("C", "D", "E", "F")),
                tuning=gain("H", "G", 2))


def main():
    run_report(__doc__, read, COHORTS, ARMS, decisions)


if __name__ == "__main__":
    main()
