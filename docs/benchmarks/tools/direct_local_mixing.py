"""Measure mixed inner signals and audit trained direct outputs separately."""
import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median, mean

from direct_local_pairing import collect, read
from direct_local_switch import ARMS, PREFIX, report, summarize, verify

ROOT = Path(__file__).resolve().parents[1] / "direct-local-mixing"
DEV = range(15766, 15776)
TEST = range(15776, 15796)
GAINS = (3, 7, 12, 17)
GRID = tuple(product(GAINS, GAINS, range(5), (2, 3, 4, 6)))
REF = (3, 3, 0, 3)
CMD = (*PREFIX, "mixing")


def name(profile):
    return "/".join(map(str, profile))


def measure(corners):
    """Both target orientations must be available on the *same* graph."""
    forward, reverse = [], []
    for k, (a, b, c, d) in enumerate(zip(*corners, strict=True)):
        assert all(map(isfinite, (a, b, c, d)))
        # First interior cell has id 10. Every fifth source is inhibitory.
        if k % 5 == 4:
            a, b, c, d = -a, -b, -c, -d
        forward.append(min(a, d) - max(b, c))
        reverse.append(min(b, c) - max(a, d))
    return (min(max(forward), max(reverse)),
            sum(max(u, v) > .01 for u, v in zip(forward, reverse)),
            max(forward), max(reverse))


def audit(rows, profiles, seeds):
    corners, groups = {}, {}
    for r in rows:
        s = int(r["seed"])
        p = tuple(map(int, r["profile"].split("/")))
        key = p, s
        i = 2 * int(r["color"]) + int(r["operation"]) - 2
        assert int(r["operation"]) in (2, 3) and i in range(4)
        assert key not in groups and i not in corners.setdefault(key, {})
        x = tuple(map(float, r["sources"].split(",")))
        assert len(x) == 246
        corners[key][i] = x
        if len(corners[key]) == 4:
            groups[key] = measure([corners[key][j] for j in range(4)])
            del corners[key]
    assert not corners and set(groups) == set(product(profiles, seeds))
    stats = {}
    for p in profiles:
        d, n, f, r = zip(*(groups[p, s] for s in seeds))
        stats[p] = (sum(x > .01 for x in d), median(d), mean(n),
                    sum(x > 0 for x in d), median(f), median(r))
    return stats


def select(stats):
    def rank(p):
        e, i, gate, ticks = p
        return (*stats[p][:3], -ticks, -(e + i), -e, -gate)
    return {
        "joint": max(GRID, key=rank),
        "gains": max((p for p in GRID if p[2:] == REF[2:]), key=rank),
        "gate": max((p for p in GRID if p[:2] == REF[:2] and p[3] == REF[3]), key=rank),
        "period": max((p for p in GRID if p[:3] == REF[:3]), key=rank),
        "base": REF,
    }


def show(selected, stats):
    print("choice profile robust median-D mean-sources positive median-forward median-reverse")
    for mode, p in selected.items():
        print(mode, name(p), *(round(x, 8) for x in stats[p]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report

    def series(label, commands):
        path = base / label
        if args.collect and not path.exists():
            collect(path, commands, args.jobs)
        return read(path, commands)

    dev = audit(series("screen", [(*CMD, "screen", s) for s in DEV]), GRID, DEV)
    selected = select(dev)
    show(selected, dev)
    profiles = list(dict.fromkeys(selected.values()))
    measured = series("measure", [(*CMD, "measure", s, name(p)) for s, p in product(TEST, profiles)])
    confirm = audit(measured, profiles, TEST)
    show(selected, confirm)
    print("inner criterion", confirm[selected["joint"]][0] >= 16, flush=True)

    trained = series("train", [(*CMD, "train", s, d, name(p),
                                "controls" if p == selected["joint"] else "single")
                               for s, d, p in product(TEST, (0, 1), profiles)])
    extra = [name(p) for p in profiles[1:]]
    data = verify(trained, TEST, [*ARMS, *extra])
    report(data, TEST)
    for arm in extra:
        summarize(data, TEST, arm)


if __name__ == "__main__":
    main()
