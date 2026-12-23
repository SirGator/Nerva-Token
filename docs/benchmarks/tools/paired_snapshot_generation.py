"""Evaluate the two archives produced at one paired training update."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import time

from paired_context_report import report as context_report, write_report as write_context_report
from paired_needle_report import report as needle_report, write_report as write_needle_report
from paired_needle_report import (
    GATE_PREFIX, KEY_OVERLAP_PREFIX, STATE_PREFIX, write_gate_report, write_gate_summary,
    write_key_overlap_summary, write_state_report, write_state_summary,
)
from paired_run_audit import process_identity
from prose_paired_greedy import RECORD

TRAINING_FLAGS = (
    "--best-validation-every=", "--transformer-checkpoint=", "--transformer-checkpoint-every=",
    "--head-init-reference-width=", "--replay-segment=", "--tokenizer-from=",
    "--compare-sample-seed=", "--resume-from=", "--transformer-resume-from=", "--reference-from=",
)


def generation_command(template, output, update, sample_seed, *, context_swaps=False, needle_recall=False, nerva_archive=None, ablate_archive=False, single_write=False):
    if len(template) < 6 or "--transformer" not in template:
        raise ValueError("expected a paired train_text training command")
    probe = context_swaps or needle_recall
    options = template[6:]
    transformer = next((arg.split("=", 1)[1] for arg in options
                        if arg.startswith("--transformer-checkpoint=")), None)
    prompts = next((arg.split("=", 1)[1] for arg in options if arg.startswith("--compare-prompts=")), None)
    if transformer is None or (prompts is None and not probe):
        raise ValueError("the training command must specify Transformer checkpoints and comparison prompts")
    archive = nerva_archive or Path(template[4]) / f"validation-{update}" / "model.nt"
    reference = Path(transformer if update == int(template[5]) else f"{transformer}.update-{update}")
    prompts = None if probe else Path(prompts)
    for path in (archive, reference, *([prompts] if prompts is not None else [])):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing paired input: {path}")
    command = [*template[:4], str(output / "generation"), str(update)]
    command.extend(arg for arg in options if arg != "--keep-validation-checkpoints"
                   and not arg.startswith(TRAINING_FLAGS))
    if probe:
        command = [arg for arg in command if not arg.startswith("--compare-prompts=")]
        if single_write:
            command.append("--paired-needle-single-write")
        else:
            command.append("--paired-needle-recall" if needle_recall else "--paired-boundary-swaps")
    else:
        command.extend(("--generation-only", f"--compare-sample-seed={sample_seed}"))
    command.extend((f"--reference-from={archive}", f"--transformer-resume-from={reference}"))
    if nerva_archive:
        command.append("--reference-readout=backbone" if ablate_archive else "--reference-readout=archived")
    return command, prompts


def wait_for_validation(log, update, pid, *, final=False):
    marker = "transformer_checkpoint=" if final else f"validation_update={update} "

    def complete(stream):
        return any(line.startswith(marker) for line in stream)

    identity = process_identity(pid)
    with log.open() as stream:
        while not complete(stream):
            if identity is None or process_identity(pid) != identity:
                # The final checkpoint may have reached disk after the last read.
                if complete(stream):
                    return
                raise ValueError(f"training process {pid} ended before validation update {update} was saved")
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_command", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, help="override the binary recorded in the training command")
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--nerva-archive", type=Path,
                        help="use a fitted declarative NERVA readout for the needle probe")
    parser.add_argument("--single-write", action="store_true",
                        help="allow only the stored word to write into the archived readout")
    parser.add_argument("--aligned-query", action="store_true",
                        help="use the single written key as the final query")
    parser.add_argument("--validation-only", action="store_true",
                        help="score the validation document for a needle development probe")
    parser.add_argument("--ablate-archive", action="store_true",
                        help="score the supplied NERVA archive with its memory readout disabled")
    parser.add_argument("--additive-writes", action="store_true",
                        help="replace the archived update rule with additive writes during recall")
    parser.add_argument("--mask-filler", action="store_true", help="disable only writes inside the filler span")
    parser.add_argument("--retention", type=float, help="override associative retention during recall")
    parser.add_argument("--memory-mix", type=float, help="override the archived associative readout mix")
    parser.add_argument("--gate-bias-shift", type=float, help="shift the archived write gate bias during recall")
    parser.add_argument("--empty-memory", action="store_true", help="disable all writes while preserving the readout mix")
    parser.add_argument("--wait", nargs=2, metavar=("TRAINING_LOG", "PID"),
                        help="wait for the paired validation record before loading the archives")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sample-seed", type=int)
    mode.add_argument("--context-swaps", action="store_true")
    mode.add_argument("--needle-recall", action="store_true")
    args = parser.parse_args()
    if args.update <= 0 or (args.sample_seed is not None and args.sample_seed < 0):
        parser.error("provide a positive checkpoint update and nonnegative sampling seed")
    if args.nerva_archive and not args.needle_recall:
        parser.error("--nerva-archive requires --needle-recall")
    if args.ablate_archive and not args.nerva_archive:
        parser.error("--ablate-archive requires --nerva-archive")
    if args.single_write and (not args.nerva_archive or args.ablate_archive):
        parser.error("--single-write requires an active archived readout")
    if args.aligned_query and not args.single_write:
        parser.error("--aligned-query requires --single-write")
    if args.validation_only and not args.needle_recall:
        parser.error("--validation-only requires --needle-recall")
    if args.additive_writes and (not args.nerva_archive or args.ablate_archive):
        parser.error("--additive-writes requires an active archived readout")
    if args.mask_filler and (
        not args.nerva_archive or args.ablate_archive or args.single_write or args.empty_memory
    ):
        parser.error("--mask-filler requires an active archive without other write masks")
    if args.retention is not None and (
        not 0 <= args.retention <= 1 or not args.nerva_archive or args.ablate_archive
    ):
        parser.error("--retention requires a value in [0, 1] and an active archived readout")
    if args.memory_mix is not None and (
        not 0 < args.memory_mix <= 1 or not args.nerva_archive or args.ablate_archive
    ):
        parser.error("--memory-mix requires a mix in (0, 1] and an active archived readout")
    if args.gate_bias_shift is not None and (
        not math.isfinite(args.gate_bias_shift) or not args.nerva_archive or args.ablate_archive
    ):
        parser.error("--gate-bias-shift requires a finite shift and an active archived readout")
    if args.empty_memory and (
        not args.nerva_archive or args.ablate_archive or args.single_write or args.gate_bias_shift is not None
    ):
        parser.error("--empty-memory requires an active archive without write overrides")
    template = json.loads(args.training_command.read_text())
    if args.wait:
        log, pid = args.wait
        if not pid.isascii() or not pid.isdecimal() or int(pid) <= 0:
            parser.error("--wait requires a positive process ID")
        wait_for_validation(Path(log), args.update, int(pid), final=args.update == int(template[5]))
    command, prompts = generation_command(template, args.output,
                                          args.update, args.sample_seed, context_swaps=args.context_swaps,
                                          needle_recall=args.needle_recall, nerva_archive=args.nerva_archive,
                                          ablate_archive=args.ablate_archive, single_write=args.single_write)
    if args.binary is not None:
        command[0] = str(args.binary.resolve())
    if args.validation_only:
        command.append("--needle-validation-only")
    if args.aligned_query:
        command.append("--needle-aligned-query")
    if args.mask_filler:
        command.append("--needle-mask-filler")
    if args.additive_writes:
        command.append("--needle-additive-writes")
    if args.retention is not None:
        command.append(f"--needle-retention={args.retention}")
    if args.memory_mix is not None:
        command.append(f"--needle-memory-mix={args.memory_mix}")
    if args.gate_bias_shift is not None:
        command.append(f"--needle-gate-bias-shift={args.gate_bias_shift}")
    if args.empty_memory:
        command.append("--needle-empty-memory")
    args.output.mkdir()
    (args.output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    name = "needle.log" if args.needle_recall else "context.log" if args.context_swaps else "generation.log"
    log = args.output / name
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"snapshot evaluation failed, see {log}")
    if args.context_swaps or args.needle_recall:
        expected_documents = {Path(command[3]).name, *(
            Path(arg.split("=", 1)[1]).name for arg in command if arg.startswith("--test-extra=")
        )}
        parse = needle_report if args.needle_recall else lambda log: context_report(log, window_details=True)
        log_text = log.read_text()
        rows = list(parse(log_text))
        if args.validation_only:
            expected_documents = {Path(command[2]).name}
        if {row[0] for row in rows} != expected_documents:
            raise ValueError("paired context probe scored a different document set than requested")
        name = "needle.tsv" if args.needle_recall else "context-windows.tsv"
        with (args.output / name).open("w") as stream:
            if args.needle_recall:
                write_needle_report(stream, rows)
            else:
                write_context_report(stream, rows, window_details=True)
        if args.needle_recall and any(line.startswith(GATE_PREFIX) for line in log_text.splitlines()):
            with (args.output / "write-gates.tsv").open("w") as stream:
                write_gate_report(stream, log_text)
            with (args.output / "write-gate-summary.tsv").open("w") as stream:
                write_gate_summary(stream, log_text)
        if args.needle_recall and (args.empty_memory
                                  or any(line.startswith(STATE_PREFIX) for line in log_text.splitlines())):
            with (args.output / "memory-state.tsv").open("w") as stream:
                write_state_report(stream, log_text)
            with (args.output / "memory-state-summary.tsv").open("w") as stream:
                write_state_summary(stream, log_text, require_empty=args.empty_memory)
        if args.needle_recall and any(line.startswith(KEY_OVERLAP_PREFIX) for line in log_text.splitlines()):
            with (args.output / "write-key-overlap-summary.tsv").open("w") as stream:
                write_key_overlap_summary(stream, log_text)
        print(f"verified {len(expected_documents)} {'validation' if args.validation_only else 'test'} documents")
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
