"""Measure the signed effects of adjacent input digits on the earlier output position."""

import argparse
import math
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import median

import dialog_assistant_year_change as y

b, s, t = y.b, y.s, y.t
PAIRS = ("12", "09", "38", "47", "56")


def quadruple(q, k, digits):
    a, z = digits
    if not (
        0 <= k < 3 and digits in PAIRS and len(q.answer) == 4 and q.prompt.count(q.answer) == 1
    ):
        raise ValueError("need adjacent positions in one date")
    out = []
    for text in (a + a, z + z, a + z, z + a):
        target = q.answer[:k] + text + q.answer[k + 2 :]
        out.append(
            replace(
                q,
                key=f"{q.key}-{k}-{text}",
                answer=target,
                prompt=q.prompt.replace(q.answer, target),
            )
        )
    return out


def design(parts):
    panels, _ = y.design(parts)
    pairs = []
    for label, rows in panels.items():
        for q in rows[: len(rows) // 5]:
            for k, chars in product(range(3), PAIRS):
                aa, zz, az, za = quadruple(q, k, chars)
                name = label, k, chars
                pairs.extend([(name, aa, zz), (name, az, za)])
    return pairs


def check_encoding(idx, pairs, ports):
    s.check_words(idx, s.queries(pairs), ports)
    ids = y.digit_ids(ports)
    spans = []
    for (name, aa, zz), (other, az, za) in zip(pairs[::2], pairs[1::2], strict=True):
        if name != other:
            raise ValueError("reordered controls")
        _, _k, (a, z) = name
        for case in (aa, zz, az, za):
            if idx[case.answer] != [ids[d] for d in case.answer]:
                raise ValueError("non-atomic numeric answer")
        x, w, u, v = (idx[h.prompt] for h in (aa, zz, az, za))
        p, q, r, h = (
            y.delta(one, two, ids[a], ids[z]) for one, two in ((x, v), (u, w), (x, u), (v, w))
        )
        if not (p == q == r + 1 == h + 1):
            raise ValueError("stimuli differ outside the two adjacent ports")
        spans.append(p)
    return spans


def capture(model, root, engine, pairs):
    meta = model["meta"]
    net = root / (t.training.recipe_stem(meta["settings"]) + ".nvt")
    digest = b.engines.digest
    if (digest(net), digest(engine), digest(root / "train.tsv")) != tuple(
        meta[k] for k in ("sha256", "engine_sha256", "training_sha256")
    ) or t.delays(meta["settings"]):
        raise ValueError("expected the original frozen model and clock")
    ports, idx = t.lex.coverage.read(engine, root / "train.tsv", t.lex.STANDARD, s.queries(pairs))
    if ports != t.expected_ports():
        raise ValueError("changed ports")
    spans = check_encoding(idx, pairs, ports)
    options = ["--device", "0", "probe"]
    probes = s.paths.replay(
        [engine, *options, net], s.stm("intact", pairs), lambda lines: s.pack(lines, pairs, idx)
    )
    return {
        "model": meta["sha256"],
        "engine": meta["engine_sha256"],
        "options": options,
        "spans": spans,
        "probes": probes,
    }


def effects(aa, bb, ab, ba):
    """All four logits are oriented as A minus B, including cases with a B target."""
    first = (aa + ab - ba - bb) / 2
    second = (aa + ba - ab - bb) / 2
    reverse = ab - ba
    if not math.isclose(first - second, reverse, abs_tol=1e-8):
        raise ValueError("inconsistent signed contrasts")
    return first, second, reverse


def margin(row, a, b, size):
    top, rank, x, z, log_z = row
    if (
        not 0 <= top < size
        or not 1 <= rank <= size
        or not all(map(math.isfinite, (x, z, log_z)))
        or log_z + s.EPS < max(x, z)
        or (top == a and rank != 1)
        or (rank == 1 and x < z)
        or (top == b and z < x)
    ):
        raise ValueError("invalid output comparison")
    return x - z


def score(rows, a, z, size):
    u, v, w, r = rows
    x = margin(u, a, z, size)
    y0 = -margin(v, z, a, size)
    p = margin(w, a, z, size)
    q = -margin(r, z, a, size)
    first, second, reverse = effects(x, y0, p, q)
    return Counter(
        n=1,
        repeated=(u[0], v[0]) == (a, z),
        same=w[0] == r[0],
        positive=reverse > s.EPS,
        direction=p > s.EPS and q < -s.EPS,
        both=(w[0], r[0]) == (a, z),
        back=(w[0], r[0]) == (z, a),
        content=x - y0 > s.EPS,
    ), (first, second, reverse)


def analyse(data, model, pairs, ports):
    meta = model["meta"]
    if (
        data["model"] != meta["sha256"]
        or data["engine"] != meta["engine_sha256"]
        or data["options"] != ["--device", "0", "probe"]
        or t.delays(meta["settings"])
    ):
        raise ValueError("unexpected graph or runtime")
    digits = y.digit_ids(ports)
    runs = s.paths.unpack(data["probes"], s.FMT, s.stm("intact", pairs))
    stats = defaultdict(Counter)
    changes = defaultdict(list)
    for ((part, k, chars), _, _), span in zip(pairs[::2], data["spans"], strict=True):
        if not isinstance(span, int) or span < 2:
            raise ValueError("invalid stimulus timing")
        rows = [next(runs) for _ in range(4)]
        c, values = score(rows, digits[chars[0]], digits[chars[1]], len(ports))
        for kind in (chars, "all"):
            stats[part, k, kind].update(c)
            changes[part, k, kind].append(values)
    if next(runs, None) is not None:
        raise ValueError("excess decisions")
    return stats, changes


def run(args):
    pairs = design(b.reading.inventory(args.data))
    ports = t.expected_ports()
    schedule = None
    for arm in y.rs.ARMS:
        filename = f"{arm}-{t.SEED}"
        model = b.read(args.archive / (filename + ".json.gz"))
        path = (args.root or args.archive) / ("year-order-" + filename + ".json.gz")
        if args.root and not path.exists():
            if not args.binary:
                raise ValueError("original binary required")
            obs = capture(model, args.root / filename, args.binary, pairs)
            analyse(obs, model, pairs, ports)
            b.save(path, obs)
        data = b.read(path)
        if schedule is not None and schedule != data["spans"]:
            raise ValueError("changed token timing")
        schedule = data["spans"]
        stats, changes = analyse(data, model, pairs, ports)
        for key, c in stats.items():
            if key[2] not in ("12", "all"):
                continue
            print(
                arm,
                key[0],
                key[1] + 1,
                key[2],
                *[
                    c[k]
                    for k in (
                        "n",
                        "content",
                        "repeated",
                        "same",
                        "positive",
                        "direction",
                        "both",
                        "back",
                    )
                ],
                *[round(median(v), 6) for v in zip(*changes[key], strict=True)],
            )
        print(arm, "pass", stats["dev", 0, "12"]["both"] >= 6, data["probes"]["costs"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    run(cli.parse_args())
