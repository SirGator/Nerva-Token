"""Audit whether changing a distant stored word reverses candidate preference."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys


HEADER = ("document", "case", "filler_tokens", "needle", "candidate", "nerva_loss", "transformer_loss")


def report(log):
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
    groups = defaultdict(list)
    for (document, case, length), rows in sorted(cases.items()):
        words = sorted({needle for needle, _ in rows})
        if len(words) != 2 or set(rows) != {(needle, candidate) for needle in words for candidate in words}:
            raise ValueError(f"{document}/{case}/{length}: missing counterfactual scores")
        groups[document, length].append((case, words, rows))
    for (document, length), rows in sorted(groups.items()):
        if [case for case, _, _ in rows] != list(range(6)):
            raise ValueError(f"{document}/{length}: expected six cases")
        lengths = sorted(other for book, other in groups if book == document)
        if len(lengths) != 2 or lengths[0] != 32:
            raise ValueError(f"{document}: expected short and long filler")
        original = groups[document, lengths[0]]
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


def write_report(stream, rows):
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("document", "filler_tokens", "model", "pairs", "correct_choices",
                     "both_choices_correct", "ties", "mean_margin"))
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    rows = list(report(args.log.read_text()))
    if not rows:
        raise ValueError("no scored needle cases")
    write_report(sys.stdout, rows)


if __name__ == "__main__":
    main()
