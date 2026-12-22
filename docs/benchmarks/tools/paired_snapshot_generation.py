"""Generate from the two archives produced at one paired training update."""

import argparse
import json
from pathlib import Path
import subprocess

from prose_paired_greedy import RECORD

TRAINING_FLAGS = (
    "--best-validation-every=", "--transformer-checkpoint=", "--transformer-checkpoint-every=",
    "--head-init-reference-width=", "--replay-segment=", "--tokenizer-from=",
    "--compare-sample-seed=",
)


def generation_command(template, output, update, sample_seed):
    if len(template) < 6 or "--transformer" not in template:
        raise ValueError("expected a paired train_text training command")
    options = template[6:]
    transformer = next((arg.split("=", 1)[1] for arg in options
                        if arg.startswith("--transformer-checkpoint=")), None)
    prompts = next((arg.split("=", 1)[1] for arg in options if arg.startswith("--compare-prompts=")), None)
    if transformer is None or prompts is None:
        raise ValueError("the training command must specify Transformer checkpoints and comparison prompts")
    archive = Path(template[4]) / f"validation-{update}" / "model.nt"
    reference = Path(f"{transformer}.update-{update}")
    prompts = Path(prompts)
    for path in (archive, reference, prompts):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing paired input: {path}")
    command = [*template[:4], str(output / "generation"), str(update)]
    command.extend(arg for arg in options if arg != "--keep-validation-checkpoints"
                   and not arg.startswith(TRAINING_FLAGS))
    command.extend(("--generation-only", f"--compare-sample-seed={sample_seed}",
                    f"--reference-from={archive}", f"--transformer-resume-from={reference}"))
    return command, prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_command", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--sample-seed", type=int, required=True)
    args = parser.parse_args()
    if args.update <= 0 or args.sample_seed < 0:
        parser.error("provide a positive checkpoint update and nonnegative sampling seed")
    command, prompts = generation_command(json.loads(args.training_command.read_text()), args.output,
                                          args.update, args.sample_seed)
    args.output.mkdir()
    (args.output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    log = args.output / "generation.log"
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"generation failed, see {log}")
    lines = [line for line in log.read_text().splitlines() if line.startswith("comparison_prompt=")]
    expected = [line for line in prompts.read_text().splitlines() if line.strip()]
    if not expected or len(lines) != len(expected):
        raise ValueError("generation did not cover all supplied prompts")
    for number, (line, prompt) in enumerate(zip(lines, expected, strict=True), 1):
        record = RECORD.fullmatch(line)
        if record is None or int(record[1]) != number or json.loads(record[2]) != prompt:
            raise ValueError(f"generation changed prompt {number}")
    print(f"verified {len(lines)} prompt pairs")


if __name__ == "__main__":
    main()
