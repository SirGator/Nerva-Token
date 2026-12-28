"""Audit synchronized training and deployment stimulus durations."""
import argparse
from itertools import product
from pathlib import Path

from direct_local_flow import compare
from direct_local_onset import PREFIX, load, summary

ROOT = Path(__file__).resolve().parents[1] / "direct-local-duration"
DEV = range(16246, 16252)
TEST = range(16252, 16272)
STEPS = range(3, 7)
SETTINGS = ("3/3/3/3/0/0", "3/1/3/3/0/0", "3/1/17/1/1/1")
ARMS = [f"{t}-{m}/{p}" for t, m, p in product(STEPS, ("24", "mix2"), SETTINGS)]


def duration(arm):
    return int(arm.split("-")[0])


def commands(seeds, arms, selected=None):
    return [(*PREFIX, "onset", "flow", "duration", s, d, arm,
             *(("controls",) if arm == selected else ()))
            for s, d, arm in product(seeds, (0, 3), arms)]


def run(root, jobs):
    data = load(root / "screen", DEV, ARMS, jobs=jobs, build=commands, duration=duration)
    scores = {a: (*summary(data, DEV, a), -duration(a)) for a in ARMS}
    choice = max(sorted(a for a in ARMS if duration(a) > 3), key=scores.get)
    print("choice", choice, scores[choice], flush=True)
    name = choice.split("-")[1]
    profiles = [f"{t}-{name}" for t in STEPS] + [f"3-{m}/{SETTINGS[0]}" for m in ("24", "mix2")]
    arms = list(dict.fromkeys(profiles))
    compare(root, choice, jobs, profiles[0], arms, TEST, commands, duration=duration)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    print("arm single pair free given mixed perfect ties quality")
    run(args.collect or args.report, args.jobs if args.collect else None)
