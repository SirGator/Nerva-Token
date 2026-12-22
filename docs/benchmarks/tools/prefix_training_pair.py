"""Train both prefix arms and publish audited loss and context reports."""

import argparse
from pathlib import Path
import subprocess
import sys

from associative_write_fit import RULES


def run(binary, corpus, output, models, rule, updates, prefix_tokens, key_block, retention):
    tools = Path(__file__).parent
    seeds = [int(model.split("=", 1)[0]) for model in models]
    output.mkdir()
    fit = [sys.executable, tools / "associative_write_fit.py", binary, corpus]
    options = [
        f"--rule={rule}", f"--updates={updates}", f"--prefix-tokens={prefix_tokens}",
        f"--sample-prefix-tokens={prefix_tokens}", f"--key-block={key_block}",
        f"--fixed-retention={retention}", "--read-before-write",
        *(f"--model={model}" for model in models),
    ]
    for arm in ("cold", "warm"):
        subprocess.run([*fit, output / arm, *options, f"--prefix-ablation={arm}"], check=True)

    report = [sys.executable, tools / "prefix_training_report.py", output / "cold", output / "warm",
              *(f"{seed}-{rule}" for seed in seeds)]
    (output / "training.tsv").write_bytes(subprocess.check_output(report))

    for arm in ("cold", "warm"):
        archives = [f"seed{seed}{rule.replace('-', '')}={output / arm / f'{seed}-{rule}.nt'}" for seed in seeds]
        subprocess.run([sys.executable, tools / "pruning_history.py", binary, corpus,
                        output / f"{arm}-history", "--readout-ablation", *archives], check=True)

    (output / "context.tsv").write_bytes(subprocess.check_output(
        [*report, "--history", output / "cold-history", output / "warm-history"],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--model", action="append", required=True, metavar="SEED=TRAINING_CHECKPOINT")
    parser.add_argument("--rule", choices=RULES, default="normalized-delta")
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--prefix-tokens", type=int, default=256)
    parser.add_argument("--key-block", type=int, default=64)
    parser.add_argument("--fixed-retention", type=float, default=0.995)
    args = parser.parse_args()
    run(args.binary, args.corpus, args.output, args.model, args.rule, args.updates,
        args.prefix_tokens, args.key_block, args.fixed_retention)


if __name__ == "__main__":
    main()
