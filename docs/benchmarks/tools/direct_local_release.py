"""Does learning on pre-weight release improve self-organized selection?"""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from direct_local_pairing import collect, read
from direct_local_switch import ARMS, PREFIX, report, summarize, verify

ROOT = Path(__file__).resolve().parents[1] / "direct-local-release"
DEV = range(15796, 15802)
TEST = range(15802, 15822)
SCALES = ((1, .5), (.5, .5), (.25, .25), (1, 1))
GRID = tuple((method, c, a, rate) for method, (c, a), rate in
             product(("x", "u"), SCALES, (.003, .012, .03)))
EPOCHS = 64, 256, 1024
BASE = 1, .5, .003, 256
CMD = (*PREFIX, "release")


def name(profile):
    return "/".join(map(str, profile))


def curves():
    return [(*CMD, s, d, name(p), "curve", 1024) for s, d, p in product(DEV, (0, 1), GRID)]


def quality(data, seeds, arm):
    groups, successes, probability = {}, {}, []
    for s in seeds:
        successes[s] = 0
        for d in (0, 1):
            cases = [data[arm, s, d, i, m] for i, m in product((0, 1), (2, 3))]
            groups[s, d] = all(r[0] for r in cases)
            successes[s] += sum(r[0] for r in cases)
            probability.extend(r[3] for r in cases)
    return (sum(groups[s, 0] and groups[s, 1] for s in seeds), sum(groups.values()),
            sum(successes.values()), mean(probability)), successes


def compare(data, seeds, left, right, threshold=16, wins=14):
    a, b = [quality(data, seeds, arm)[1] for arm in (left, right)]
    gain = sum(a.values()) - sum(b.values())
    up = sum(a[s] > b[s] for s in seeds)
    down = sum(a[s] < b[s] for s in seeds)
    print(left, "vs", right, "gain", gain, "wins", up, down, "criteria",
          gain >= threshold and up >= wins, gain <= -threshold and down >= wins)


def select(data):
    def rank(p):
        method, c, a, lr, epochs = p
        return (*quality(data, DEV, name(p))[0], -epochs, -lr, -c, -a, method == "x")

    profiles = [(*p, e) for p, e in product(GRID, EPOCHS)]
    for method, epochs in product(("x", "u"), EPOCHS):
        best = max((p for p in profiles if p[0] == method and p[-1] == epochs), key=rank)
        summarize(data, DEV, name(best))
    return max(profiles, key=rank)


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

    dev = verify(series("curves", curves()), DEV,
                 [name((*p, e)) for p, e in product(GRID, EPOCHS)], controls=False)
    best = select(dev)
    print("choice", name(best), flush=True)
    profiles = list(dict.fromkeys([best] + [(mode, *rest) for rest in (best[1:], BASE)
                                             for mode in ("x", "u")]))
    commands = [(*CMD, s, d, name(p[:-1]), "controls" if p == best else "single", p[-1])
                for s, d, p in product(TEST, (0, 1), profiles)]

    def alias(p):
        return "local" if best == p else name(p)

    extra = [name(p) for p in profiles[1:]]
    data = verify(series("confirmation", commands), TEST, [*ARMS, *extra])
    report(data, TEST)
    for arm in extra:
        summarize(data, TEST, arm)
    for params in dict.fromkeys((best[1:], BASE)):
        compare(data, TEST, alias(("u", *params)), alias(("x", *params)))


if __name__ == "__main__":
    main()
