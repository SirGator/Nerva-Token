"""Audit local recruitment with a partial constant response term."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from direct_local_flow import compare
from direct_local_onset import PREFIX, load, read, summary

ROOT = Path(__file__).resolve().parents[1] / "direct-local-level"
DEV = range(16312, 16318)
TEST = range(16318, 16338)
PROFILES = ("steep", "uniform")
DIVISORS = (0, 256, 64, 32, 16, 8, 4, 2, 1)
ARMS = [f"{p}/{d}" for p, d in product(PROFILES, DIVISORS)]


def commands(seeds, arms, selected=None):
    return [(*PREFIX, "onset", "flow", "level", s, d, arm, *(("controls",) if arm == selected else ()))
            for s, d, arm in product(seeds, (0, 3), arms)]


def selection(root, jobs=None):
    data = load(root / "screen", DEV, ARMS, jobs=jobs, build=commands)
    scores = {}
    for a in ARMS:
        profile, divisor = a.split("/")
        scores[a] = (*summary(data, DEV, a), int(divisor), profile == "uniform")
    choice = max((a for a in ARMS if not a.endswith("/0")), key=scores.get)
    print("choice", choice, scores[choice], flush=True)
    return choice


def confirmation(root, selected, jobs=None):
    profile, divisor = selected.split("/")
    arms = [f"{p}/{d}" for p, d in product(PROFILES, ("0", divisor))]
    compare(root, selected, jobs, profile + "/0", arms, TEST, commands)
    counts = Counter()
    for row in read(root / "test", commands(TEST, arms, selected)):
        if row["arm"] in arms:
            for contact in row["edges"].split(","):
                counts[row["arm"], contact.split(":")[3]] += 1
    print("formed", dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    base = args.collect or args.report
    jobs = args.jobs if args.collect else None
    print("arm single pair free given mixed perfect ties quality")
    pick = selection(base, jobs)
    confirmation(base, pick, jobs)
