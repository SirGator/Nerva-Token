"""Fit two associative write rules on matched Gutenberg windows."""

import argparse
import ast
import csv
import json
import math
import re
from pathlib import Path
import struct
import subprocess
import sys


RULES = ("delta", "normalized-delta")
SEEDS = (17, 37, 91)
TRAIN = ("pg11.txt", "pg12.txt", "pg76.txt")
VALIDATION = "pg514.txt"
TEST = ("pg55.txt", "pg16.txt")


def score_rows(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
    scores = {}
    for row in rows:
        key = (row["split"], Path(ast.literal_eval(row["document"])).name)
        count = int(row["predictions"])
        loss = float(row["loss"])
        correct = int(row["correct"])
        if key in scores or count <= 0 or not 0 <= correct <= count or not math.isfinite(loss) or loss < 0:
            raise ValueError(f"{path}: invalid scores for {key}")
        scores[key] = (count, correct, loss, float(row["slow"]))
    expected = {("validation", VALIDATION), *(("test", name) for name in TEST)}
    if scores.keys() != expected or any(not 0 <= values[3] <= 1 for values in scores.values()):
        raise ValueError(f"{path}: unexpected documents or retention")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--read-before-write", action="store_true")
    parser.add_argument("--fixed-retention", type=float)
    parser.add_argument("--prefix-ablation", choices=("warm", "cold"), default="warm",
                        help="include or discard the prefix of otherwise identical sampled windows")
    parser.add_argument("--prefix-tokens", type=int)
    parser.add_argument("--sample-prefix-tokens", type=int)
    parser.add_argument("--rule", choices=RULES)
    parser.add_argument("--key-block", type=int)
    parser.add_argument("--address-rate", type=float)
    parser.add_argument("--gate-rate", type=float)
    parser.add_argument("--model", action="append", metavar="SEED=TRAINING_CHECKPOINT",
                        help="replace the default model set with the specified checkpoints")
    parser.add_argument("--history-output", type=Path,
                        help="run the matched backbone/readout history ablation after all fits succeed")
    args = parser.parse_args()
    if args.history_output is not None and (args.history_output == args.output or args.history_output.exists()):
        parser.error("--history-output must be a distinct new directory")
    models = {}
    for value in args.model or ():
        seed, separator, path = value.partition("=")
        if not separator or not seed.isascii() or not seed.isdecimal() or not path or int(seed) in models:
            parser.error(f"invalid model identity {value!r}")
        checkpoint = Path(path)
        if not checkpoint.is_file():
            parser.error(f"checkpoint does not exist: {checkpoint}")
        models[int(seed)] = checkpoint
    if not models:
        models = {seed: args.corpus / f"bpe128-matched-8192-{seed}" / "training.nt" for seed in SEEDS}
    if args.key_block is not None and args.key_block <= 0:
        parser.error("--key-block must be positive")
    if args.updates <= 0:
        parser.error("--updates must be positive")
    if args.fixed_retention is not None and not 0 <= args.fixed_retention <= 1:
        parser.error("--fixed-retention must be finite and in [0, 1]")
    if any(value is not None and value <= 0 for value in (args.prefix_tokens, args.sample_prefix_tokens)):
        parser.error("prefix lengths must be positive")
    if args.address_rate is not None and (not math.isfinite(args.address_rate) or args.address_rate < 0):
        parser.error("--address-rate must be finite and nonnegative")
    if args.gate_rate is not None and (not math.isfinite(args.gate_rate) or args.gate_rate < 0):
        parser.error("--gate-rate must be finite and nonnegative")
    args.output.mkdir()
    fixed_bits = None if args.fixed_retention is None else struct.pack("f", args.fixed_retention)
    archives = {}
    with (args.output / "summary.csv").open("w", newline="") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(("seed", "rule", "updates", "targets", "split", "document",
                        "predictions", "correct", "loss", "retention"))
        for seed, checkpoint in models.items():
            baseline = None
            for rule in (args.rule,) if args.rule else RULES:
                output = args.output / f"{seed}-{rule}"
                order_flags = ["--read-before-write"] if args.read_before_write else []
                retention_flags = [] if args.fixed_retention is None else [f"--fixed-retention={args.fixed_retention}"]
                prefix_flags = [f"--{name}={value}" for name, value in (
                    ("prefix-tokens", args.prefix_tokens),
                    ("sample-prefix-tokens", args.sample_prefix_tokens),
                ) if value is not None]
                fit_flags = [f"--{name}={value}" for name, value in (
                    ("address-rate", args.address_rate), ("gate-rate", args.gate_rate),
                ) if value is not None] or ["--freeze-backbone"]
                key_flags = [] if args.key_block is None else [f"--key-block={args.key_block}"]
                command = [str(args.binary.resolve()), "--fit-associative",
                           str(checkpoint),
                           str(output.with_suffix(".nt")), str(args.updates), "0.15",
                           str(args.corpus / VALIDATION), f"--write-rule={rule}", *order_flags, *retention_flags, *fit_flags, *key_flags,
                           f"--prefix-ablation={args.prefix_ablation}", *prefix_flags, "--train-context=48", "--eval-context=96",
                           "--predictions-per-update=96", *[str(args.corpus / name) for name in TRAIN],
                           "--", *[str(args.corpus / name) for name in TEST]]
                output.with_suffix(".command.json").write_text(json.dumps(command, indent=2) + "\n")
                with output.with_suffix(".tsv").open("w") as rows, output.with_suffix(".log").open("w") as log:
                    subprocess.run(command, stdout=rows, stderr=log, check=True)
                if args.address_rate is not None:
                    counts = re.search(r"address_key_coefficients_changed=(\d+) address_query_coefficients_changed=(\d+)",
                                       output.with_suffix(".log").read_text())
                    if counts is None or any((int(changed) > 0) != (args.address_rate > 0)
                                             for changed in counts.groups()):
                        raise ValueError(f"{output}: address changes do not match requested training")
                if args.gate_rate is not None:
                    changed = re.search(r"gate_coefficients_changed=(\d+)", output.with_suffix(".log").read_text())
                    if changed is None or (int(changed[1]) > 0) != (args.gate_rate > 0):
                        raise ValueError(f"{output}: gate changes do not match requested training")
                scores = score_rows(output.with_suffix(".tsv"))
                if fixed_bits is not None and any(struct.pack("f", values[3]) != fixed_bits for values in scores.values()):
                    raise ValueError(f"{output}: exported retention differs from fixed retention")
                counts = {key: values[0] for key, values in scores.items()}
                if baseline is not None and counts != baseline:
                    raise ValueError(f"unmatched evaluation target counts for seed {seed}")
                baseline = counts
                for (split, name), values in scores.items():
                    table.writerow((seed, rule, args.updates, args.updates * 96, split, name, *values))
                stream.flush()
                label = f"seed{seed}{rule.replace('-', '')}"
                archives[label] = output.with_suffix(".nt")
    if args.history_output is not None:
        tool = Path(__file__).with_name("pruning_history.py")
        subprocess.run(
            [sys.executable, tool, args.binary, args.corpus, args.history_output,
             "--readout-ablation", *(f"{label}={path}" for label, path in archives.items())],
            check=True,
        )


if __name__ == "__main__":
    main()
