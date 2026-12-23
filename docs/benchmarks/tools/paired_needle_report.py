"""Audit whether changing a distant stored word reverses candidate preference."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys


HEADER = ("document", "case", "filler_tokens", "needle", "candidate", "nerva_loss", "transformer_loss")
GATE_PREFIX = "needle_gate\t"
STATE_PREFIX = "needle_state\t"
KEY_OVERLAP_PREFIX = "needle_key_overlap\t"
GATE_FIELDS = ("document", "case", "filler_tokens", "needle", "needle_strength", "filler_strength_sum")


def write_gate_report(stream, log):
    rows = (line.removeprefix(GATE_PREFIX) for line in log.splitlines() if line.startswith(GATE_PREFIX))
    stream.write("\t".join(GATE_FIELDS) + "\n")
    for row in rows:
        stream.write(row + "\n")


def write_state_report(stream, log):
    stream.write("document\tcase\tfiller_tokens\tneedle\tprequery_state_l2_norm\n")
    for line in log.splitlines():
        if line.startswith(STATE_PREFIX):
            stream.write(line.removeprefix(STATE_PREFIX) + "\n")


def write_state_summary(stream, log, *, require_empty=False):
    write_prompt_scalar_summary(stream, log, STATE_PREFIX, "norm", require_empty=require_empty)


def write_key_overlap_summary(stream, log):
    write_prompt_scalar_summary(stream, log, KEY_OVERLAP_PREFIX, "weighted_overlap_sq")


def write_prompt_scalar_summary(stream, log, prefix, name, *, require_empty=False):
    measurements = {}
    for line in log.splitlines():
        if not line.startswith(prefix):
            continue
        document, case, length, needle, value = line.removeprefix(prefix).split("\t")
        key = Path(json.loads(document)).name, int(case), int(length), json.loads(needle)
        value = float(value)
        if key in measurements or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key}: duplicate or invalid {name} measurement")
        if require_empty and value != 0:
            raise ValueError(f"{key}: empty-memory control produced a nonzero state")
        measurements[key] = value
    expected = {(*case, needle) for case, rows in load_scores(log).items() for needle, _ in rows}
    if measurements.keys() != expected:
        raise ValueError(f"the {name} probe did not cover the paired recall prompts")
    groups = defaultdict(list)
    for (document, _, length, _), value in measurements.items():
        groups[document, length].append(value)
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("document", "filler_tokens", "prompts", f"min_{name}", f"mean_{name}", f"max_{name}"))
    for (document, length), values in sorted(groups.items()):
        writer.writerow((document, length, len(values), f"{min(values):.9f}",
                         f"{math.fsum(values) / len(values):.9f}", f"{max(values):.9f}"))


def write_gate_summary(stream, log):
    """Compare mean needle strength with mean strength per filler position."""
    groups = defaultdict(list)
    seen = set()
    for line in log.splitlines():
        if not line.startswith(GATE_PREFIX):
            continue
        document, case, length, needle, strength, mass = line.removeprefix(GATE_PREFIX).split("\t")
        document = Path(json.loads(document)).name
        case, length = int(case), int(length)
        strength, mass = float(strength), float(mass)
        key = document, case, length, json.loads(needle)
        if key in seen or length < 0 or not 0 <= strength <= 1 or not 0 <= mass <= length:
            raise ValueError(f"{key}: duplicate or invalid write-gate measurement")
        seen.add(key)
        groups[document, length].append((strength, mass))
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("document", "filler_tokens", "prompts", "mean_needle_strength",
                     "mean_filler_strength", "needle_minus_filler"))
    for (document, length), rows in sorted(groups.items()):
        needle_mean = math.fsum(strength for strength, _ in rows) / len(rows)
        filler_mean = math.fsum(mass for _, mass in rows) / (len(rows) * length) if length else None
        writer.writerow((document, length, len(rows), f"{needle_mean:.9f}",
                         "NA" if filler_mean is None else f"{filler_mean:.9f}",
                         "NA" if filler_mean is None else f"{needle_mean - filler_mean:+.9f}"))


def load_scores(log):
    lines = log.splitlines()
    start = lines.index("\t".join(HEADER))
    cases = defaultdict(dict)
    score_lines = (line for line in lines[start:] if not line.startswith((GATE_PREFIX, STATE_PREFIX, KEY_OVERLAP_PREFIX)))
    for row in csv.DictReader(score_lines, delimiter="\t", quoting=csv.QUOTE_NONE):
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


def summarize(cases, *, models=("nerva", "transformer"), tolerance=0.0):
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
        for index, model in enumerate(models):
            pairs = []
            for _, (left, right), scores in rows:
                pairs.append((scores[left, right][index] - scores[left, left][index],
                              scores[right, left][index] - scores[right, right][index]))
            flat = [margin for pair in pairs for margin in pair]
            yield (document, length, model, len(pairs), sum(value > tolerance for value in flat),
                   sum(a > tolerance and b > tolerance for a, b in pairs),
                   sum(abs(value) <= tolerance for value in flat),
                   f"{math.fsum(flat) / len(flat):+.9f}")


def transformer_scores(scores):
    return {case: {pair: loss[1] for pair, loss in rows.items()} for case, rows in scores.items()}


def ablation_residual(active, ablated):
    active_scores, ablated_scores = load_scores(active), load_scores(ablated)
    if transformer_scores(active_scores) != transformer_scores(ablated_scores):
        raise ValueError("ablation scored different cases or different Transformer values")
    residual = {case: {pair: (loss[0] - ablated_scores[case][pair][0],)
                       for pair, loss in rows.items()} for case, rows in active_scores.items()}
    yield from summarize(residual, models=("nerva_memory_delta",), tolerance=1e-5)


def compare_readouts(logs):
    reference = None
    for label, log in logs.items():
        scores = load_scores(log)
        transformer = transformer_scores(scores)
        if reference is not None and transformer != reference:
            raise ValueError(f"{label}: different cases or different Transformer scores")
        reference = transformer
        yield from ((label, *row) for row in summarize(scores))


def write_target_losses(stream, logs):
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("arm", "document", "filler_tokens", "model", "targets", "mean_target_nll"))
    for arm, log in logs.items():
        groups = defaultdict(list)
        for (document, _, length), rows in load_scores(log).items():
            groups[document, length].extend(
                losses for (needle, candidate), losses in rows.items() if needle == candidate
            )
        for (document, length), rows in sorted(groups.items()):
            for index, model in enumerate(("nerva", "transformer")):
                loss = math.fsum(row[index] for row in rows) / len(rows)
                writer.writerow((arm, document, length, model, len(rows), f"{loss:.9f}"))



def write_report(stream, rows, *, multiple=False):
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    fields = ("document", "filler_tokens", "model", "pairs", "correct_choices",
              "both_choices_correct", "ties", "mean_margin")
    writer.writerow(("arm", *fields) if multiple else fields)
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--compare-readout", action="append", default=[], metavar="ARM=LOG",
                        help="compare another readout to the primary backbone log")
    options.add_argument("--ablation-residual", type=Path,
                         help="score only the change in preference against the same archive with memory disabled")
    args = parser.parse_args()
    if args.ablation_residual:
        write_report(sys.stdout, list(ablation_residual(args.log.read_text(), args.ablation_residual.read_text())))
    elif args.compare_readout:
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
