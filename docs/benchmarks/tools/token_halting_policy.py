"""Fit token-specific early exits and replay them on independent text."""

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
import subprocess

from associative_write_fit import SEEDS, TEST, VALIDATION
from halting_depth_fit import MODES, TARGETS

HORIZON = 8
MIN_OBSERVATIONS = 8


def choose_ids(rows):
    costs = defaultdict(list)
    for row in rows:
        if int(row["followup_tokens"]) == HORIZON:
            cost = float(row["shallow_loss"]) - float(row["full_loss"]) + float(row["followup_loss_delta"])
            if not math.isfinite(cost):
                raise ValueError("nonfinite depth probe cost")
            costs[int(row["input_token"])].append(cost)
    return sorted(token for token, values in costs.items()
                  if len(values) >= MIN_OBSERVATIONS and math.fsum(values) <= 0.0)


def run(command, path):
    with path.open("w") as stream:
        subprocess.run(command, stdout=stream, check=True)
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "fits", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    binary = args.binary.resolve()
    baseline = args.output / "full-depth.ids"
    baseline.write_text("")
    with (args.output / "summary.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("training", "seed", "split", "document", "halt_token_ids", "targets", "early",
                         "steps", "full_loss", "policy_loss", "loss_delta"))
        for mode in MODES:
            for seed in SEEDS:
                label = f"{mode}-{seed}"
                model = args.fits / f"{label}.nt"
                probe = run([binary, "--probe-halting-depth", model, "48", str(TARGETS), f"--followup={HORIZON}",
                             args.corpus / VALIDATION], args.output / f"{label}-fit.tsv")
                if len(probe) != TARGETS or {Path(row["document"]).name for row in probe} != {VALIDATION}:
                    raise ValueError(f"{label}: invalid validation probe")
                ids = choose_ids(probe)
                policy = args.output / f"{label}.ids"
                policy.write_text(" ".join(map(str, ids)) + "\n")
                prefix = [binary, "--score-token-halting", model, "48", str(TARGETS)]
                documents = [args.corpus / book for book in (VALIDATION, *TEST)]
                full = run([*prefix, baseline, *documents], args.output / f"{label}-full.tsv")
                adaptive = run([*prefix, policy, *documents], args.output / f"{label}-policy.tsv")
                if len(full) != len(documents) or len(adaptive) != len(documents):
                    raise ValueError(f"{label}: incomplete policy evaluation")
                for book, base, result in zip(documents, full, adaptive, strict=True):
                    early, steps, targets = (int(result[key]) for key in ("early", "iterations", "targets"))
                    before, after = float(base["loss"]), float(result["loss"])
                    if (base["document"] != result["document"] or Path(result["document"]).name != book.name
                            or targets != TARGETS or int(base["targets"]) != targets
                            or int(base["early"]) or int(base["iterations"]) != 2 * targets
                            or not 0 <= early <= targets or steps != 2 * targets - early
                            or not all(math.isfinite(x) and x >= 0 for x in (before, after))):
                        raise ValueError(f"{label}: incomparable policy trace")
                    split = "validation" if book.name == VALIDATION else "test"
                    writer.writerow((mode, seed, split, book.name, len(ids), targets, early, steps,
                                     f"{before:.9f}", f"{after:.9f}", f"{after-before:.9f}"))
                stream.flush()


if __name__ == "__main__":
    main()
