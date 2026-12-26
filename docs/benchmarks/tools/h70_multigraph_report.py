"""Audit H70-H and evaluate recovery and benefit separately for both cohorts."""

from h70_read_report import read_design, run_report
from h70_update_report import DELAYS, HEADER, TRIALS

COHORTS = {
    "a": (range(1501, 1511), (1601, 1603)),
    "b": (range(1521, 1531), (1607, 1609)),
}
ARMS = ("OpenRead", "Pair", "Static", "Multi", "Erased")


def read(paths):
    return read_design(paths, COHORTS, ARMS)


def decisions(rows, seed, fillers):
    def gain(control, delay, min_points):
        delta = sum(rows[seed, f, delay, "Multi"]["before_and_after"]
                    - rows[seed, f, delay, control]["before_and_after"] for f in fillers)
        return 100 * delta >= min_points * len(fillers) * TRIALS

    short = all(gain("OpenRead", d, -5) for d in (0, 16))
    recovery = short and gain("OpenRead", 64, -5) and gain("Pair", 64, 5)
    benefit = short and gain("OpenRead", 64, 5) and gain("Static", 64, 5)
    return dict(recovery=recovery, benefit=benefit)


def main():
    run_report(__doc__, read, COHORTS, ARMS, decisions)


if __name__ == "__main__":
    main()
