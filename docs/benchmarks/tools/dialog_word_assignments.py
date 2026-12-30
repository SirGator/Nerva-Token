"""Compare answer supervision across matched questions, definitions and shuffled pairs."""

import argparse
import math
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_word_suffix as tail
from dialog_train import loss_field

m, r = tail.m, tail.r
ORDERS = {"question": (1, 2, 4, 5, 0, 3), "definition": (0, 2, 3, 5, 1, 4)}
DOSES = {"light": (1, 1), "normal": (4, 1), "strong": (32, 1), "sharp": (4, 0.25)}
ARMS = {"plain": ("question", 0, 1)}
ARMS.update(
    {
        f"{name}-{dose}": (name, *DOSES[dose])
        for dose, name in product(DOSES, ("question", "definition", "shift"))
    }
)


def rearrange(group, kind):
    if len(group) != 24:
        raise ValueError("expected four groups of six")
    order = ORDERS["question" if kind == "shift" else kind]
    out = [group[k + i] for k in range(0, 24, 6) for i in order]
    if kind == "shift":
        # Rotate only the two unknown responses within the same animal
        # across the four groups. Equal animal contrasts stay unchanged.
        for j in (1, 3):
            part = out[j::6]
            out[j::6] = part[1:] + part[:1]
    if Counter(group) != Counter(out) or any(
        out[i].answer[0] == out[i + 1].answer[0] for i in range(0, 24, 2)
    ):
        raise ValueError("changed example counts or equal labels")
    return tuple(out)


def prepare(seed, arm):
    kind, weight, temp = ARMS[arm]
    original, opts, code, _ = tail.prepare(seed, "finish")
    batches = [rearrange(group, kind) for group in original]
    train, _ = m.words(seed)
    forms = {m.h.hint(k, k, i) for k in train for i in m.z.CATEGORY}
    if len({code.encode(answer)[0] for answer in (*m.z.CATEGORY.values(), m.z.UNKNOWN)}) != 3:
        raise ValueError("expected three distinct first targets")
    if weight:
        opts += ["--contrast-prefix", "1", str(weight), str(temp)]
    return batches, opts, code, m.t.selection(batches, forms)


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, arms, seeds, design=prepare)


def accounting(run):
    field = loss_field(run["settings"])
    _, weight, _ = ARMS[run["arm"]]
    prev = 0
    for v in run["curve"]:
        step = int(v["update"])
        if (
            step <= prev
            or int(v["targets"]) != 48 * step
            or not math.isfinite(float(v[field]))
            or float(v[field]) < 0
        ):
            raise ValueError("invalid objective or progression")
        if weight and int(v["interval_mass"]) != (step - prev) * (48 + weight * 12):
            raise ValueError("changed weight or missing pairs")
        prev = step


def verify(data):
    if tuple(data["arms"]) != tuple(ARMS) or tuple(data["seeds"]) != tuple(m.z.SEEDS):
        raise ValueError("incomplete study")
    for run in data["runs"]:
        accounting(run)
    return m.n.verify_design(data, prepare, m.words, set(ARMS), full=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs))
    m.describe(r.read(args.archive), audit=verify)
