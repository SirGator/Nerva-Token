"""Audit intrinsic receiver regulation on paired dictionaries."""
import argparse
import math
from itertools import product
from pathlib import Path

from direct_local_pairing import ARMS, EXAMPLE, collect, key, read, summarize, verify

ROOT = Path(__file__).resolve().parents[1] / "direct-local-offset"
SCALES = ("off", "0", "0.025", "0.05", "0.1", "0.2", "0.4", "1")
DEV = range(15626, 15631)
TEST = range(15631, 15651)


def commands(mode, selected):
    seeds, scales = (DEV, SCALES) if mode == "development" else (TEST, [selected])
    return [(EXAMPLE, "--local-pairing", "offset", seed, shift, mode, a)
            for seed, shift, a in product(seeds, (0, 3), scales)]


def pairs(rows, seeds, metric):
    return [sum(all(rows[seed, shift, j][metric] for shift in (0, 3))
                for j in range(8)) for seed in seeds]


def audit(path, selected, jobs):
    development = selected is None
    mode = "development" if development else "confirmation"
    experiment = commands(mode, selected)
    if jobs:
        collect(path, experiment, jobs)
    seeds = DEV if development else TEST
    arms = SCALES if development else ("fixed", *ARMS, "zeroed")
    metrics = {arm: {} for arm in arms}
    state = {}
    losses = {arm: [] for arm in arms}
    for row in read(path, experiment):
        seed, shift, j = (int(row[k]) for k in ("seed", "shift", "row"))
        arm = row["scale"] if development else row["arm"]
        if development:
            assert row["arm"] == ("fixed" if arm == "off" else "local")
        else:
            assert row["scale"] == ("off" if arm == "fixed" else selected)
        assert key(row) == (3, 0.003, 256)
        assert (seed, shift, j) not in metrics[arm]
        metrics[arm][seed, shift, j] = verify(row)
        raw = list(map(float, row["logits"].split(",")))
        labels = (16, int(row["target"]), 17)
        losses[arm].extend(math.log(math.fsum(map(math.exp, raw[i:i + 18]))) - raw[i + t]
                           for i, t in zip((0, 18, 36), labels))
        offsets = tuple(map(float, row["offsets"].split(",")))
        assert len(offsets) == 18 and all(abs(x) <= 0.5 for x in offsets)
        if arm in ("off", "fixed", "zeroed"):
            assert not any(offsets)
        counts = tuple(int(row[x]) for x in ("e", "i", "live_e", "live_i"))
        assert state.setdefault((arm, seed, shift), (counts, offsets)) == (counts, offsets)
    if not development:
        for seed, shift in product(seeds, (0, 3)):
            counts, offsets = state["local", seed, shift]
            for arm in ("block-e", "block-i", "no-write"):
                assert state[arm, seed, shift] == (counts, offsets)
            assert state["zeroed", seed, shift][0] == counts
            assert state["random", seed, shift][0][:2] == counts[:2]
    print("arm both3 both2 free2 verb free3 verb-NLL modal stop within-verbs")
    both = {}
    order = {}
    for arm, observed in metrics.items():
        assert set(observed) == set(product(seeds, (0, 3), range(8)))
        both[arm] = pairs(observed, seeds, 2)
        both2 = pairs(observed, seeds, 0)
        print(arm, sum(both[arm]), sum(both2), *summarize(observed.values()))
        if development and arm != "off":
            order[arm] = (-sum(both[arm]), -sum(both2), -sum(v[2] for v in observed.values()),
                          math.fsum(v[3] for v in observed.values()), float(arm))
    if development:
        return min(order, key=order.get)
    for arm in arms:
        loss = losses[arm]
        print(arm, "mean loss", round(math.fsum(loss) / len(loss), 6))
        if arm != "local":
            delta = [a - b for a, b in zip(both["local"], both[arm])]
            print("local vs", arm, "delta", sum(delta), "wins/ties/losses",
                  sum(v > 0 for v in delta), delta.count(0), sum(v < 0 for v in delta))
    quality = sum(both["local"])
    print("criterion", quality >= 128 and quality - max(sum(both[a]) for a in ("fixed", "random")) >= 40)
    return both


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or ROOT
    jobs = args.jobs if args.collect else None
    best = audit(base / "development", None, jobs)
    print("selected", best, flush=True)
    audit(base / "confirmation", best, jobs)


if __name__ == "__main__":
    main()
