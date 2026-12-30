"""Train the native output cells on assignments of two responses to two prompts."""

import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path

import dialog_identifier_prefix as pref
import dialog_mirror as mirror

g, lex, base, p, r = pref.g, mirror.lex, mirror.base, pref.p, pref.r
# Number of output events, weight per differing assignment, loss temperature.
# 'unrelated' permutes only the second member of each training pair inside
# the batch. The opposite names remain present, but not paired for the loss.
ARMS = {
    "plain": (0, 0, 1),
    "first": (1, 4, 1),
    "both": (2, 4, 1),
    "unrelated": (1, 4, 1),
    "strong": (1, 32, 1),
    "sharp": (1, 4, 0.25),
    "coupled": (2, 4, 0.25),
}
N = 10752
B = 32


def paired(block, unrelated):
    left, right = block[16:24], block[24:]
    if len(block) != B or any(
        (a.name, a.prompt, a.answer) == (b.name, b.prompt, b.answer)
        or (a.name, a.op, a.n) != (b.name[::-1], b.op, b.n)
        for a, b in zip(left, right, strict=True)
    ):
        raise ValueError("unmatched name reversals")
    if unrelated:
        # Keep distinct first labels. Do not select on any held-out word.
        def valid(order):
            return all(
                a.name[0] != b.name[0] and a.name != b.name[::-1]
                for a, b in zip(left, order, strict=True)
            )

        rotated = (right[shift:] + right[:shift] for shift in range(1, len(right)))
        order = next((x for x in rotated if valid(x)), None)
        if order is None:
            order = next((x for x in permutations(right) if valid(x)), None)
        if order is None:
            raise ValueError("unmatched control group")
        right = order
    return tuple(zip(left, right, strict=True))


def samples(arm):
    if arm not in ARMS:
        raise ValueError("unknown answer contrast")
    original = list(mirror.samples("aligned"))
    if len(original) != N:
        raise ValueError("unexpected mirror corpus")
    out = []
    for i in range(0, N, B):
        group = original[i : i + B]
        # Duplicate the common examples within their batch to give them
        # exactly zero supplemental loss. A complementary split in the next
        # epoch restores the original two-epoch counts of every example.
        pairs = paired(group, arm == "unrelated")
        for j in (0, 8):
            out.extend(x for q in group[j : j + 8] for x in (q, q))
            out.extend(x for pair in pairs for x in pair)
    if Counter(out) != Counter(original + original):
        raise ValueError("example budget changed")
    return out


def corpus(arm):
    return "".join(f"{r.prompt}\t{r.answer}\n" for r in samples(arm))


def selection():
    return "".join(f"{i}\n" for i in range(0, 2 * N, 2) if i % B < 16)


def lessons():
    return [[(i, i + B) for i in range((e % 2) * B, 2 * N, 2 * B)] for e in range(18)]


def recipe(seed, arm):
    n, w, t = ARMS[arm]
    args = mirror.recipe(seed) + ["--lessons", "stages"]
    if n:
        args += ["--contrast-prefix", n, w, t]
    return args


def sites(rows, enc):
    # Independent count in actual output IDs, including cases where one
    # orientation is a single merged token. Never align by byte position.
    counts = Counter()
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        x, y = enc[a.answer], enc[b.answer]
        if i % B < 16 and (a != b or x != y):
            raise ValueError("unexpected contrast on common data")
        for k in range(2):
            counts[k] += int(x[k] != y[k])
    return counts[0], counts[1]


def prepare(path, binary, arm):
    path.mkdir(exist_ok=False, parents=True)
    (path / "train.tsv").write_text(corpus(arm), encoding="utf-8")
    (path / "words.txt").write_text(selection(), encoding="ascii")
    (path / "stages").write_text(base.audit.lesson_text(lessons(), 2 * N), encoding="ascii")
    rows = samples(arm)
    ports, enc = lex.coverage.read(
        binary, path / "train.tsv", 256, sorted({x.answer for x in rows}), lexicon="words.txt"
    )
    digest = p.sha("".join(f"{i}\t{r.text.hex()}\n" for i, r in enumerate(ports)))
    counts = (sum(p.prompt + p.answer for p in ports) - 2 * N, sum(p.answer for p in ports))
    if digest != lex.PORTS or counts != tuple(2 * x for x in mirror.COUNTS):
        raise ValueError("changed direct port code or data budget")
    return sites(rows, enc)


def cases():
    from dataclasses import replace

    qs = list(mirror.samples("aligned"))
    result = []
    for i in range(0, N, B):
        for a, b in paired(qs[i : i + B], False):
            result.extend((a, replace(b, key=b.key + "-reversed")))
    return result + list(base.task.panel())


def fit(args):
    n = prepare(args.train, args.binary, args.arm)
    if n != expected_sites(args.arm):
        raise ValueError(f"changed label alignment: {n}")
    checkpoint = base.jobs.train(
        args.train,
        recipe(args.seed, args.arm),
        binary=args.binary,
        device=args.device,
        checkpoint_every=6,
    )
    result = g.capture(args, checkpoint, study="contrast", probes=cases())
    result["contrast"]["sites"] = list(n)
    return result


def expected_sites(arm):
    return (5376, 5162 if arm == "unrelated" else 5300)


def verify(result):
    study = result["contrast"]
    arm = study["arm"]
    n, w, _ = ARMS[arm]
    m, curve = study["metadata"], study["curve"]
    controls = expected_sites(arm)
    if (
        study["ticks"] != 2
        or study["wait"] != 0
        or tuple(study["sites"]) != controls
        or m["lexicon_sha256"] != p.sha(selection())
        or m["sha256"] != result["sha256"]
        or m["engine_sha256"] != result["engine_sha256"]
        or result["options"] != ["--device", str(m["device"]), "batch"]
        or m["checkpoint_every"] != 6
        or study["ports"] != lex.PORTS
        or m["settings"] != list(map(str, recipe(study["seed"], arm)))
        or int(curve[-1]["transitions"]) != 18 * mirror.COUNTS[0]
        or int(curve[-1]["targets"]) != 18 * mirror.COUNTS[1]
    ):
        raise ValueError("unmatched measurement or input budget")
    pairs = [tuple(s.split("\t")) for s in corpus(arm).splitlines()]
    base.audit.inspect_run(m, curve, [], pairs, [], "practice", lessons=lessons())
    if n:
        ordinary = int(curve[-1]["targets"])
        total = sum(int(v["interval_mass"]) for v in curve)
        if total - ordinary != 9 * w * sum(controls[:n]):
            raise ValueError("wrong number of supervised contrasts")
    qs = cases()
    take = {}
    for epoch, obs in zip(g.OBS, study["trajectory"], strict=True):
        if (
            any(obs[k] != result[k] for k in ("engine_sha256", "options"))
            or min(obs[k] for k in ("peak_rss_kib", "elapsed_s", "cpu_s")) <= 0
        ):
            raise ValueError("inconsistent observation")
        rows = obs["records"]
        if epoch == 18 and (
            obs["sha256"] != result["sha256"]
            or rows[-pref.PANEL :] != result["records"][-pref.PANEL :]
        ):
            raise ValueError("final replay changed")
        for label, idx in (("train", slice(None, -pref.PANEL)), ("new", slice(-pref.PANEL, None))):
            take[epoch, label] = pref.stats(qs[idx], rows[idx], paired=True)
    return take


def score(result):
    table = verify(result)
    study = result["contrast"]
    m, c = study["metadata"], study["curve"][-1]
    field = base.jobs.loss_field(m["settings"])
    print(
        "train",
        study["arm"],
        study["seed"],
        c["update"],
        c["transitions"],
        c["targets"],
        field,
        c[field],
        c["neurons"],
        c["edges"],
        m["elapsed_s"],
        m["peak_rss_kib"],
        m["sampled_peak_mib"],
    )
    print("epoch group", *pref.FIELDS)
    for (epoch, label), v in table.items():
        print(epoch, label, *(v[k] for k in pref.FIELDS))
    return base.score(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--seed", type=int, default=16464)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    cli.set_defaults(ticks=2, response_wait=0, plain=False)
    args = cli.parse_args()
    if args.train:
        if not args.arm or args.archive.exists():
            cli.error("specify --arm and a fresh destination")
        r.write(args.archive, fit(args))
    score(r.read(args.archive))
