"""Evaluate the two archives produced at one paired training update."""

import argparse
import json
from pathlib import Path
import subprocess

from paired_context_report import report as context_report
from prose_paired_greedy import RECORD

TRAINING_FLAGS = (
    "--best-validation-every=", "--transformer-checkpoint=", "--transformer-checkpoint-every=",
    "--head-init-reference-width=", "--replay-segment=", "--tokenizer-from=",
    "--compare-sample-seed=",
)


def generation_command(template, output, update, sample_seed, *, context_swaps=False):
    if len(template) < 6 or "--transformer" not in template:
        raise ValueError("expected a paired train_text training command")
    options = template[6:]
    transformer = next((arg.split("=", 1)[1] for arg in options
                        if arg.startswith("--transformer-checkpoint=")), None)
    prompts = next((arg.split("=", 1)[1] for arg in options if arg.startswith("--compare-prompts=")), None)
    if transformer is None or (prompts is None and not context_swaps):
        raise ValueError("the training command must specify Transformer checkpoints and comparison prompts")
    archive = Path(template[4]) / f"validation-{update}" / "model.nt"
    reference = Path(f"{transformer}.update-{update}")
    prompts = None if context_swaps else Path(prompts)
    for path in (archive, reference, *([prompts] if prompts is not None else [])):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing paired input: {path}")
    command = [*template[:4], str(output / "generation"), str(update)]
    command.extend(arg for arg in options if arg != "--keep-validation-checkpoints"
                   and not arg.startswith(TRAINING_FLAGS))
    if context_swaps:
        command = [arg for arg in command if not arg.startswith("--compare-prompts=")]
        command.append("--paired-boundary-swaps")
    else:
        command.extend(("--generation-only", f"--compare-sample-seed={sample_seed}"))
    command.extend((f"--reference-from={archive}", f"--transformer-resume-from={reference}"))
    return command, prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_command", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, help="override the binary recorded in the training command")
    parser.add_argument("--update", type=int, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sample-seed", type=int)
    mode.add_argument("--context-swaps", action="store_true")
    args = parser.parse_args()
    if args.update <= 0 or (args.sample_seed is not None and args.sample_seed < 0):
        parser.error("provide a positive checkpoint update and nonnegative sampling seed")
    command, prompts = generation_command(json.loads(args.training_command.read_text()), args.output,
                                          args.update, args.sample_seed, context_swaps=args.context_swaps)
    if args.binary is not None:
        command[0] = str(args.binary.resolve())
    args.output.mkdir()
    (args.output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    log = args.output / ("context.log" if args.context_swaps else "generation.log")
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"snapshot evaluation failed, see {log}")
    if args.context_swaps:
        expected_documents = {Path(command[3]).name, *(
            Path(arg.split("=", 1)[1]).name for arg in command if arg.startswith("--test-extra=")
        )}
        rows = list(context_report(log.read_text()))
        if {row[0] for row in rows} != expected_documents:
            raise ValueError("paired context swaps did not cover all supplied test documents")
        print(f"verified context results on {len(expected_documents)} test documents")
        return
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
