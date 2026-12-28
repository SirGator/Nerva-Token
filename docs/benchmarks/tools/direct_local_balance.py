"""Audit intrinsic-current and paired-response scale at equal exposures."""
import argparse
from itertools import product
from pathlib import Path

from direct_local_flow import compare
from direct_local_onset import PREFIX, load, summary

ROOT = Path(__file__).resolve().parents[1] / "direct-local-balance"
DEV = range(16174, 16180)
TEST = range(16180, 16200)
GROUPS = ("24", "8", "4", "mix2")
PAIRED = ("0.5", "1")
MEAN = ("0", "0.125", "0.25", "0.5", "1")
ARMS = ["/".join(fields) for fields in product(GROUPS, PAIRED, MEAN)]


def commands(seeds, arms, selected=None):
    return [(*PREFIX, "onset", "balance", s, d, arm, *(("controls",) if arm == selected else ()))
            for s, d, arm in product(seeds, (0, 3), arms)]


def selection(root, jobs=None):
    data = load(root / "screen", DEV, ARMS, jobs=jobs, build=commands)
    scores = {a: summary(data, DEV, a) for a in ARMS}
    choice = max(sorted(ARMS), key=scores.get)
    print("choice", choice, scores[choice], flush=True)
    return choice


def comparisons(profile):
    group, c, a = profile.split("/")
    main = f"{group}/1/0.5"
    profiles = [profile, main, *(k for k in ARMS if k.split("/")[0] == group),
                *(f"{g}/{c}/{a}" for g in GROUPS), "24/1/0.5"]
    return main, list(dict.fromkeys(profiles))


def confirmation(root, profile, jobs=None):
    main, arms = comparisons(profile)
    compare(root, profile, jobs, main, arms, TEST, commands)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    jobs = args.jobs if args.collect else None
    print("arm single pair free given mixed perfect ties quality")
    pick = selection(base, jobs)
    confirmation(base, pick, jobs)
