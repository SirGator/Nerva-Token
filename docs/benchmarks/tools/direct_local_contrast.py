"""Audit the contribution of the two words to all 21 direct outputs over time."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from direct_local_onset import MEASURES, PREFIX, SIZES, audit, graph, summary
from direct_local_pairing import collect, read

ROOT = Path(__file__).resolve().parents[1] / "direct-local-contrast"
TEST = range(16272, 16292)
ARMS = [f"{t}/{r}/{h}" for t, r, h in product((3, 4), (30, 60), (30, 50))]
CASES = list(product(TEST, (0, 3), ARMS))
TASKS = [(*PREFIX, "onset", "flow", "duration", "contrast", *case) for case in CASES]


def decomposition(values, seed, shift):
    """For each correct verb contrast with the other seven, in the same graph."""
    assert values.shape == (8, 4, 7, 21) and np.isfinite(values).all()
    assert (values[:, :, 0] == values[:, :1, 0]).all()
    nouns = np.arange(8)
    held = (nouns + seed) % 4
    verbs = 8 + (nouns + shift) % 8
    # Compare each verb i with the other seven on all 32 input pairs (r, c).
    scores = values[..., verbs]
    contrasts = (8*scores - scores.sum(axis=-1, keepdims=True))/7
    base = contrasts.mean(axis=(0, 1)).T
    animal = contrasts.mean(axis=1)[nouns, :, nouns] - base
    modal = contrasts.mean(axis=0)[held, :, nouns] - base
    observed = contrasts[nouns, held, :, nouns]
    interaction = observed - base - animal - modal
    assert np.allclose(base.mean(axis=0), 0, atol=1e-10)
    assert np.allclose(modal[:, 0], 0, atol=1e-10)
    assert np.allclose(interaction[:, 0], 0, atol=1e-10)
    correct = values[nouns, :, :, verbs]
    top = values.max(axis=-1)
    unique = (values == top[..., None]).sum(axis=-1) == 1
    success = unique & (top == correct)
    unknown = success[nouns, held].sum(axis=0)
    seen = success.sum(axis=(0, 1)) - unknown
    return np.stack([base.mean(axis=0), animal.mean(axis=0), modal.mean(axis=0),
                     interaction.mean(axis=0), observed.mean(axis=0), seen, unknown])


def report(path):
    data, contrasts = {}, {}
    signs = {s: {} for s in TEST}
    for (s, d, arm), row in zip(CASES, read(path, TASKS), strict=True):
        assert (s, d, arm) == (int(row["seed"]), int(row["shift"]), row["arm"])
        graph(row, signs[s], width=21)
        steps = int(arm.split("/")[0])
        key = arm, s, d
        data[key] = audit(row, True, steps)
        lines = row["responses"].split(";")
        assert len(lines) == 224
        table = np.array([list(map(float, line.split(","))) for line in lines])
        assert table.shape == (224, 21)
        values = table.reshape(8, 4, 7, 21)
        contrasts[key] = decomposition(values, s, d)
        for noun in range(8):
            c = (s + noun) % 4
            for t, event in [(0, "single_events"), (steps, "pair_events")]:
                vector = values[noun, c, t]
                predicted = vector.argmax() if (vector == vector.max()).sum() == 1 else 21
                assert int(row[event][4*noun+1+(t > 0)], 36) == predicted
    print("arm single pair free given mixed perfect ties quality")
    for arm in ARMS:
        summary(data, TEST, arm)
    print("arm tick noun modal interaction verb-contrast seen/960 held/320")
    for arm in ARMS:
        panel = np.array([contrasts[arm, s, d] for s, d in product(TEST, (0, 3))])
        for t in range(7):
            print(arm, t, *np.round(panel[:, 1:5, t].mean(axis=0), 6),
                  *panel[:, 5:, t].sum(axis=0).astype(int))
    base, changed = "4/30/30", "4/60/50"
    wins, deltas = 0, []
    for s in TEST:
        joint = (contrasts[base, s, 0] + contrasts[base, s, 3]) / 2
        wins += int(joint[1, 4] < joint[1, 3] and joint[1, 4] < -joint[2, 4] and joint[2, 4] < 0)
        deltas.append([sum(data[changed, s, d][k] - data[base, s, d][k]
                           for d in (0, 3)) for k in MEASURES[:4]])
    totals = np.sum(deltas, axis=0)
    positive = sum(row[3] > 0 for row in deltas)
    print("mechanism", wins, wins >= 14, "joint intervention", totals, positive,
          bool(totals[3] >= 1024 and positive >= 14 and all(
              v >= -.02*40*n for v, n in zip(totals[:3], SIZES))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, TASKS, args.jobs)
    report(args.collect or args.report)
