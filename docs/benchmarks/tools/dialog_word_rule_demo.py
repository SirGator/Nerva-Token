"""Train the reproducible small German demonstration. Inference uses neural_dialog chat."""

import argparse
from pathlib import Path

import dialog_word_rule_lessons as school

SEED = 16532
ARM = "fast-four"


def train(target, binary):
    spec = school.ARMS[ARM]
    batches = school.batches(SEED, spec[1])
    _, selected = school.vocabulary(batches)
    settings = school.settings(SEED, spec)
    result = school.w.execute(
        target, binary, batches, school.EPOCHS, settings, save=False, lexicon=selected
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", type=Path, help="New directory for the exercises and model")
    cli.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    args = cli.parse_args()
    if args.target.exists() or not args.binary.is_file():
        cli.error("build neural_dialog and choose a new target directory")
    record = train(args.target, args.binary)
    print("model", args.target / "model.nvt")
    print("sha256", record["final"])
    print("training", record["costs"])
