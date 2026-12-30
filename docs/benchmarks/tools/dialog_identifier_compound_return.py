"""Causal effect of the first component on the second in a frozen compound-name model."""

import argparse
import math
import struct
from collections import Counter
from pathlib import Path
from statistics import median

import dialog_identifier_compound as x
import dialog_word_order_paths as paths

FMT = struct.Struct("<HHff")
ARMS = ("intact", "cells", "traces", "empty")
CHOICES = ("first", "aligned", "swapped", "unrelated")


def parts(q):
    a, b = q.name.split("_")
    # Every name has eight different controls. Each control occurs 24 times
    # per panel, once for each side of the same reversal under each operation
    # on the cyclic pairs and four more times per side on the matched pairs.
    i, j = sorted((x.TOKENS.index(a), x.TOKENS.index(b)))
    op = x.p.OPS.index(q.op)
    if j - i in (4, 8):
        offset = (1, 2, 3, 4 if j - i == 8 else 9)[op // 2]
        k = (i if op % 2 == 0 else j) + offset
    elif j - i in (1, 2, 14, 15):
        k = (i if j - i < 8 else j) + 3 + op
    else:
        raise ValueError("unexpected control pair")
    return a, b, x.TOKENS[k % 16]


def probes(q):
    a, b, c = parts(q)
    for prefix in ("", a + "_", b + "_", c + "_"):
        yield prefix, prefix + a, prefix + b


def prompt(panel, mode):
    if mode not in ARMS:
        raise ValueError("unrecognized intervention")
    return "".join(
        "\t".join((mode, q.prompt.encode().hex(), left.encode().hex(), right.encode().hex())) + "\n"
        for q in panel
        for _, left, right in probes(q)
    )


def ids(ports):
    digest = x.p.sha("".join(f"{i}\t{v}\n" for i, v in enumerate(ports)))
    if len(ports) != 514 or digest != x.lex.PORTS:
        raise ValueError("unexpected port order")
    return {p: ports.index(p.encode().hex()) for p in (*x.TOKENS, "_")}


def pack(rows, panel, ports):
    lookup = ids(ports)
    out = bytearray()
    for q in panel:
        a, b, _ = parts(q)
        for prefix, _, _ in probes(q):
            text, forced, left, right, top, rank, v, w, _ = next(rows).rstrip("\n").split("\t")
            encoded = list(map(int, text.split(",")))
            if any(not 2 <= i < len(ports) for i in encoded):
                raise ValueError("invalid input port")
            reconstructed = b"".join(bytes.fromhex(ports[i]) for i in encoded)
            expected = f"{lookup[prefix[:-1]]},{lookup['_']}" if prefix else ""
            if (
                reconstructed != q.prompt.encode()
                or forced != expected
                or (int(left), int(right)) != (lookup[a], lookup[b])
            ):
                raise ValueError("different question or response prefix")
            out.extend(FMT.pack(int(top), int(rank), float(v), float(w)))
    if next(rows, None) is not None:
        raise ValueError("extra probe")
    return bytes(out)


def capture(run, root, binary, modes):
    checkpoint = root / (x.base.jobs.recipe_stem(x.recipe(run["arm"])) + ".nvt")
    digest = x.base.engines.digest(binary)
    if (
        digest != run["meta"]["engine_sha256"]
        or x.base.engines.digest(checkpoint) != run["meta"]["sha256"]
    ):
        raise ValueError("wrong engine or model")
    panel = x.cases()
    ports, _ = x.lex.coverage.read(binary, root / "train.tsv", 256, [], lexicon="words.txt")
    values = [v.text.hex() for v in ports]
    data = {}
    for mode in modes:
        result = paths.replay(
            [binary, "--device", "0", "probe", checkpoint],
            prompt(panel, mode),
            lambda stream: pack(stream, panel, values),
        )
        data[mode] = result
        print("probe", mode, result["costs"], flush=True)
    return {
        "sha256": run["meta"]["sha256"],
        "engine": digest,
        "arm": run["arm"],
        "ports": values,
        "modes": data,
    }


def decompose(aa, ab, ba, bb):
    """Fixed logit order A minus B. First index is prompt, second index is forced port."""
    context = (ba + bb - aa - ab) / 4
    repeat = (aa - ab + ba - bb) / 4
    bias = (aa + bb) / 2
    margin = context - repeat - abs(bias)
    if not math.isclose(margin, min(-aa, bb), abs_tol=1e-6):
        raise ValueError("inconsistent decision margin")
    return context, repeat, bias, margin


def analysis(rows, items, lookup, outputs):
    counts = Counter()
    values = []
    for j in range(0, len(items), 2):
        q, rev = items[j : j + 2]
        a, b, c = parts(q)
        if parts(rev) != (b, a, c) or (q.op, q.n) != (rev.op, rev.n):
            raise ValueError("unmatched reversal or control")
        pair = []
        for i in (j, j + 1):
            left, right, other = map(lookup.__getitem__, parts(items[i]))
            records = [next(rows) for _ in CHOICES]
            for top, rank, u, v in records:
                if (
                    top >= 514
                    or not 1 <= rank <= 514
                    or not math.isfinite(u + v)
                    or (top == left and (rank != 1 or u < v))
                    or (top == right and v < u)
                    or (u < v and rank == 1)
                ):
                    raise ValueError("invalid logit or winner")
            start, aligned, opposite, neutral = records
            if outputs is not None:
                chosen = outputs[i]["ids"]
                if not chosen or start[0] != chosen[0]:
                    raise ValueError("first port differs from free inference")
                if chosen[:2] == [left, lookup["_"]]:
                    if len(chosen) < 3 or aligned[0] != chosen[2]:
                        raise ValueError("observed third choice differs at matching prefix")
                    counts["free-prefix"] += 1
                    counts["free-second"] += aligned[0] == right
                    counts["free-repeat"] += aligned[0] == left
            counts.update(
                first=start[0] == left,
                second=aligned[0] == right,
                repeated=aligned[0] == left,
                swapped=opposite[0] == right,
                control=neutral[0] == right,
                control_echo=neutral[0] == other,
                fixed_repeat=aligned[0] == left and neutral[0] == left,
                rescued=aligned[0] == left and neutral[0] == right,
                follows=aligned[0] == left and neutral[0] == other,
                changed=aligned[0] != opposite[0],
            )
            pair.append(records)

        def d(t):
            return t[2] - t[3]

        context, rep, bias, margin = decompose(
            d(pair[0][1]), d(pair[0][2]), -d(pair[1][2]), -d(pair[1][1])
        )
        counts.update(
            context=context > 0,
            repeat=rep > 0,
            over_repeat=context > rep,
            over_bias=margin > 0,
            paired=pair[0][1][0] == lookup[b] and pair[1][1][0] == lookup[a],
            invariant=pair[0][3][0] == lookup[b] and pair[1][3][0] == lookup[a],
        )
        values.append((context, rep, abs(bias), margin))
    return counts, tuple(round(median(t), 4) for t in zip(*values, strict=True))


def describe(run, obs):
    x.verify(run)
    if (
        obs["arm"] != run["arm"]
        or obs["sha256"] != run["meta"]["sha256"]
        or obs["engine"] != run["meta"]["engine_sha256"]
        or "intact" not in obs["modes"]
    ):
        raise ValueError("incompatible measurement")
    lookup = ids(obs["ports"])
    panel = x.cases()
    for mode, scores in obs["modes"].items():
        rows = paths.unpack(scores, FMT, prompt(panel, mode))
        print(mode, scores["costs"])
        for i, split in enumerate(x.VIEWS):
            for j, style in enumerate(x.FORMATS):
                lo = (4 * i + j) * 384
                r = slice(lo, lo + 384)
                outputs = run["final"]["records"][r] if mode == "intact" else None
                counts, terms = analysis(rows, panel[r], lookup, outputs)
                print(mode, split, style, *terms, dict(counts))
        if next(rows, None) is not None:
            raise ValueError("excess observations")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--lesions", action="store_true")
    args = cli.parse_args()
    prior = x.r.read(args.baseline)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a new archive")
        x.r.write(
            args.archive, capture(prior, args.root, args.binary, ARMS if args.lesions else ARMS[:1])
        )
    describe(prior, x.r.read(args.archive))
