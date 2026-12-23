"""Audit whether changing a distant stored word reverses candidate preference."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys


HEADER = ("document", "case", "filler_tokens", "needle", "candidate", "nerva_loss", "transformer_loss")


def load_scores(log):
    lines = log.splitlines()
    start = lines.index("\t".join(HEADER))
    cases = defaultdict(dict)
    for row in csv.DictReader(lines[start:], delimiter="\t", quoting=csv.QUOTE_NONE):
        key = Path(json.loads(row["document"])).name, int(row["case"]), int(row["filler_tokens"])
        pair = tuple(json.loads(row[name]) for name in ("needle", "candidate"))
        losses = tuple(float(row[name]) for name in HEADER[-2:])
        if pair in cases[key] or not all(math.isfinite(loss) and loss >= 0 for loss in losses):
            raise ValueError(f"{key}: duplicate or invalid needle score")
        cases[key][pair] = losses
    if not cases:
        raise ValueError("no scored needle cases")
    return cases


def report(log):
    yield from summarize(load_scores(log))


def summarize(cases):
    groups = defaultdict(list)
    for (document, case, length), rows in sorted(cases.items()):
        words = sorted({needle for needle, _ in rows})
        if len(words) != 2 or set(rows) != {(needle, candidate) for needle in words for candidate in words}:
            raise ValueError(f"{document}/{case}/{length}: missing counterfactual scores")
        groups[document, length].append((case, words, rows))
    layouts = {
        document: sorted(length for book, length in groups if book == document)
        for document, _ in groups
    }
    if len({tuple(lengths) for lengths in layouts.values()}) != 1:
        raise ValueError("needle distances differ across documents")
    for (document, length), rows in sorted(groups.items()):
        if [case for case, _, _ in rows] != list(range(6)):
            raise ValueError(f"{document}/{length}: expected six cases")
        lengths = layouts[document]
        if lengths[:-1] not in ([32], [0, 32]) or lengths[-1] <= 32:
            raise ValueError(f"{document}: expected short and long filler, optionally with a near control")
        original = groups[document, 32]
        if [words for _, words, _ in original] != [words for _, words, _ in rows]:
            raise ValueError(f"{document}: candidate words changed across distances")
        for index, model in enumerate(("nerva", "transformer")):
            pairs = []
            for _, (left, right), scores in rows:
                pairs.append((scores[left, right][index] - scores[left, left][index],
                              scores[right, left][index] - scores[right, right][index]))
            flat = [margin for pair in pairs for margin in pair]
            yield (document, length, model, len(pairs), sum(value > 0 for value in flat),
                   sum(a > 0 and b > 0 for a, b in pairs), sum(value == 0 for value in flat),
                   f"{math.fsum(flat) / len(flat):+.9f}")


def compare_readouts(logs):
    reference = None
    for label, log in logs.items():
        scores = load_scores(log)
        transformer = {case: {pair: loss[1] for pair, loss in rows.items()}
                       for case, rows in scores.items()}
        if reference is not None and transformer != reference:
            raise ValueError(f"{label}: different cases or different Transformer scores")
        reference = transformer
        yield from ((label, *row) for row in summarize(scores))



def write_report(stream, rows, *, multiple=False):
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    fields = ("document", "filler_tokens", "model", "pairs", "correct_choices",
              "both_choices_correct", "ties", "mean_margin")
    writer.writerow(("arm", *fields) if multiple else fields)
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--compare-readout", action="append", default=[], metavar="ARM=LOG",
                        help="compare another readout to the primary backbone log")
    args = parser.parse_args()
    if args.compare_readout:
        logs = {"backbone": args.log.read_text()}
        for entry in args.compare_readout:
            label, separator, path = entry.partition("=")
            if not label or not separator or not path or label in logs:
                parser.error(f"invalid or duplicate readout arm {entry!r}")
            logs[label] = Path(path).read_text()
        write_report(sys.stdout, list(compare_readouts(logs)), multiple=True)
    else:
        write_report(sys.stdout, list(report(args.log.read_text())))


if __name__ == "__main__":
    main()
