"""Separate time to process an answer from the effect of its preceding letter."""

import argparse
import base64
import math
import struct
from collections import Counter
from pathlib import Path

import dialog_word_order_paths as paths
import dialog_word_serial_tempo as t

w, x, r = t.w, t.x, t.r
BASE = t.BASE.with_name("serial-tempo.json.gz")
# Index of top port, rank of desired port, logit difference desired minus top.
ROW = struct.Struct("<BBf")
POSITIONS = (1, 2)
MODES = ("normal", "silent", "other")


def request(prompt, previous):
    """A None occupies the same three ticks as a one-tick letter plus two silent ticks."""
    if len(prompt) != 8 or prompt[-1] not in "12" or prompt[3] != "|":
        raise ValueError("unexpected late-cue question")
    parts = [[prompt, 2]]
    for letter in previous:
        if letter is None:
            parts[-1][1] += 3
        else:
            if letter not in x.s.ALPHABET:
                raise ValueError("expected one answer letter")
            parts.append([letter, 2])
    return (
        "\t".join(
            [prompt.encode().hex(), str(parts[0][1]), "intact", ""]
            + [f"stimulus={ch.encode().hex()}/{n}" for ch, n in parts[1:]]
        )
        + "\n"
    )


def probes(groups):
    for group in groups:
        for i, q in enumerate(group):
            alt = group[i ^ 1]
            for k in POSITIONS:
                ref = q.answer[:k]
                for mode, event in zip(MODES, (ref[-1], None, alt.answer[k - 1]), strict=True):
                    yield q, alt, i % 2, k, mode, request(q.prompt, [*ref[:-1], event])


def pack(stream, groups):
    buf = bytearray()
    for (q, _, _, k, _, _), line in zip(probes(groups), stream, strict=True):
        clock, *fields = line.split()
        z = list(map(float, fields))
        if int(clock) != 10 + 3 * k or len(z) != 11 or not all(map(math.isfinite, z)):
            raise ValueError("wrong physical clock or output")
        target = w.SYMBOLS.index(q.answer[k])
        u = max(range(11), key=lambda j: (z[j], j))
        rank = 1 + sum(v > z[target] for v in z)
        buf.extend(ROW.pack(u, rank, z[target] - z[u]))
    return bytes(buf)


def stimulus(groups):
    return "".join(last for *_, last in probes(groups))


def measure(run, root, engine):
    model = root / "feedback" / str(run["seed"]) / "model.nvt"
    if w.engines.digest(model) != run["final"]:
        raise ValueError("different frozen graph")
    groups = x.parts(run["seed"], "late")["novel"]
    obs = paths.replay([engine, "timeline", model], stimulus(groups), lambda s: pack(s, groups))
    return dict(seed=run["seed"], model=run["final"], **obs)


def count(groups, obs, raw):
    stats = Counter()
    for (q, alt, role, k, mode, _), (u, rank, gap) in zip(
        probes(groups), ROW.iter_unpack(raw), strict=True
    ):
        if not (
            0 <= u < 11
            and 1 <= rank <= 11
            and math.isfinite(gap)
            and gap <= 0
            and ((rank == 1) == (gap == 0))
        ):
            raise ValueError("bad output statistics")
        letter = w.SYMBOLS[u]
        hit = letter == q.answer[k]
        if hit and rank != 1:
            raise ValueError("wrong winning margin")
        key = (role, k)
        if mode == "normal":
            normal = (u, rank, gap)
            ok = hit
            reached = obs[q.prompt][:k] == q.answer[:k]
            if reached and obs[q.prompt][k] != letter:
                raise ValueError("free answer disagrees on identical prefix")
            stats[key, "n"] += 1
            stats[key, "reached"] += reached
            stats[key, "free"] += reached and hit
            stats[key, "correct"] += ok
            stats[key, "repeat"] += q.answer[k - 1] == letter
            stats[key, "second"] += rank == 2
        else:
            if mode == "other" and q.answer[k - 1] == alt.answer[k - 1]:
                if normal != (u, rank, gap):
                    raise ValueError("identical feedback changed results")
                continue
            stats[key, mode, "n"] += 1
            stats[key, mode, "won"] += ok
            stats[key, mode, "changed"] += normal[0] != u
            stats[key, mode, "lost"] += ok and not hit
            stats[key, mode, "gained"] += hit and not ok
            stats[key, mode, "with_prefix"] += reached and ok and not hit
            stats[key, mode, "with_prefix_gain"] += reached and hit and not ok
    return stats


def report(trials, runs):
    total = Counter()
    for trial, run in zip(trials, runs, strict=True):
        p = x.parts(run["seed"], "late")
        if (
            trial["seed"] != run["seed"]
            or trial["model"] != run["final"]
            or trial["inputs"] != w.sha(stimulus(p["novel"]))
            or run["settings"] != t.settings(run["seed"], "feedback")
        ):
            raise ValueError("mismatched timeline")
        obs = w.decode(run["observations"][-1], t.b.questions(x.pool(p)))
        stats = count(p["novel"], obs, base64.b64decode(trial["records"], validate=True))
        total.update(stats)
        print(
            run["seed"], "normal", *[stats[(i, k), "correct"] for i in range(2) for k in POSITIONS]
        )
    for role in range(2):
        for k in POSITIONS:
            key = (role, k)
            print(
                "role",
                role + 1,
                "letter",
                k + 1,
                *[total[key, m] for m in ("n", "reached", "free", "correct", "repeat", "second")],
            )
            for mode in MODES[1:]:
                print(
                    mode,
                    *[
                        total[key, mode, m]
                        for m in (
                            "n",
                            "won",
                            "changed",
                            "lost",
                            "gained",
                            "with_prefix",
                            "with_prefix_gain",
                        )
                    ],
                )
    print(
        "seconds CPU KiB",
        *[sum(t["costs"][k] for t in trials) for k in ("elapsed_s", "cpu_s")],
        max(t["costs"]["peak_rss_kib"] for t in trials),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    base = r.read(BASE)
    runs = [v for v in base["runs"] if v["arm"] == "feedback"]
    if [v["seed"] for v in runs] != list(x.SEEDS):
        raise ValueError("unexpected grid")
    if args.root:
        if (
            not args.binary
            or w.engines.digest(args.binary) != base["engine"]
            or args.archive.exists()
        ):
            cli.error("specify original --binary and a fresh destination")
        r.write(args.archive, [measure(v, args.root, args.binary) for v in runs])
    report(r.read(args.archive), runs)
