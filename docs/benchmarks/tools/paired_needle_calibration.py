"""Fit matched Token recall arms and audit their paired held-out results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from paired_needle_report import (
    GATE_PREFIX, STATE_PREFIX, ablation_residual, compare_readouts, write_gate_summary,
    write_report, write_state_summary, write_target_losses,
)


UPDATE = re.compile(r"^needle_update=(\d+) filler=(\d+) targets=(\d+) loss=\S+(?: inputs=(\d+))?$", re.MULTILINE)


def describe_input(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path.resolve()), "sha256": digest}


def describe_book_splits(training, held_out):
    training_books = [describe_input(path) for path in training]
    held_out_books = [describe_input(path) for path in held_out]
    if {book["sha256"] for book in training_books} & {book["sha256"] for book in held_out_books}:
        raise ValueError("calibration books must be separate from validation and test books")
    return training_books, held_out_books


def reuse_completed_fit(source, arm, current_manifest, archive, log):
    receipt_path = source / f"{arm}-training.result.json"
    if not receipt_path.is_file():
        return None
    manifest = json.loads((source / "inputs.json").read_text())
    settings = ("updates", "training_filler_tokens")
    files = ("binary", "checkpoint")
    same_settings = all(manifest[key] == current_manifest[key] for key in settings)
    same_files = all(manifest[key]["sha256"] == current_manifest[key]["sha256"] for key in files)
    current_books = [book["sha256"] for book in current_manifest["training_books"]]
    source_books = [book["sha256"] for book in manifest["training_books"]]
    if not (same_settings and same_files and current_books == source_books):
        raise ValueError("the completed fit used different training inputs")
    receipt = json.loads(receipt_path.read_text())
    for name, destination in (("archive", archive), ("log", log)):
        shutil.copy2(source / destination.name, destination)
        if describe_input(destination)["sha256"] != receipt[f"{name}_sha256"]:
            raise ValueError(f"{arm}: the reused {name} failed its recorded checksum")
    return receipt["fit_seconds"]


def check_budget(log, updates, long_filler=32):
    expected = [(str(i + 1), str(long_filler * (i % 2)), "8") for i in range(updates)]
    records = UPDATE.findall(log)
    if [row[:3] for row in records] != expected:
        raise ValueError("the needle fit changed its update, context, or target budget")
    if not any(row[3] for row in records):
        return None
    if not all(row[3] for row in records):
        raise ValueError("the needle fit only reported some input counts")
    framing = {int(inputs) - int(targets) * int(filler) for _, filler, targets, inputs in records}
    if len(framing) != 1 or min(framing) < 8:
        raise ValueError("the needle fit changed its input framing")
    return sum(int(row[3]) for row in records)


def training_arms(*, addressed, masked_addressed, diverse, only_masked):
    if only_masked:
        return ["masked-addressed", "masked-diverse"]
    arms = ["backbone", "memory"]
    if addressed or masked_addressed or diverse:
        arms.append("addressed")
    if masked_addressed or diverse:
        arms.append("masked-addressed")
    if diverse:
        arms.append("masked-diverse")
    return arms


def readout_controls(arm, *, ablate_mask, all_writes, empty_memory=False, query_controls=False, filler_control=False):
    if not arm.startswith("masked-"):
        controls = [(None, arm)]
        if ablate_mask and (arm in ("unmasked-diverse", "attention-diverse") or "-gate-" in arm):
            controls.append(("--ablate-archive", f"{arm}-ablated"))
        if empty_memory and "-gate-" in arm:
            controls.append(("--empty-memory", f"{arm}-empty"))
        if filler_control and ("-gate-" in arm or arm in ("memory", "addressed", "unmasked-diverse")):
            controls.append(("--mask-filler", f"{arm}-masked-filler"))
        if query_controls and "-gate-" in arm:
            controls.extend([
                ("--single-write", f"{arm}-single-write"),
                ("--aligned-query", f"{arm}-aligned-query"),
            ])
        return controls
    controls = [("--single-write", arm)]
    if ablate_mask:
        controls.append(("--ablate-archive", f"{arm}-ablated"))
    if all_writes:
        controls.append((None, f"{arm}-all-writes"))
    return controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("paired_command", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("training_books", type=Path, nargs="+")
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--long-filler", type=int, default=32,
                        help="train on alternating zero and this many filler tokens")
    parser.add_argument("--reuse-training-from", type=Path,
                        help="read verified completed fits from a previous run into the new output")
    parser.add_argument("--snapshot-update", type=int, required=True)
    parser.add_argument("--addressed", action="store_true", help="include trainable key and query maps")
    parser.add_argument("--masked-addressed", action="store_true",
                        help="include trainable maps with one supervised write per sequence")
    parser.add_argument("--diverse", action="store_true",
                        help="include masked training with diverse words from the training books")
    parser.add_argument("--only-masked", action="store_true", help="compare only the compact and diverse masked word pools")
    parser.add_argument("--ablate-mask", action="store_true", help="also evaluate the write-mask comparison arms without memory")
    parser.add_argument("--empty-memory", action="store_true",
                        help="also score each gated archive with no writes and its own readout mix")
    parser.add_argument("--query-controls", action="store_true",
                        help="also score each gated archive with a single write and learned or aligned query")
    parser.add_argument("--filler-control", action="store_true",
                        help="also evaluate supported associative arms with filler writes disabled")
    parser.add_argument("--all-writes", action="store_true",
                        help="also evaluate each masked archive without a positional write mask")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--unmasked-diverse", action="store_true",
                            help="compare diverse training with and without the positional write mask")
    comparison.add_argument("--write-gate", action="store_true",
                            help="compare fixed and trainable write gates on the diverse pool")
    comparison.add_argument("--write-rule", action="store_true",
                            help="compare normalized-delta and additive writes with trainable gates")
    comparison.add_argument("--mixed-filler", action="store_true",
                            help="mask filler writes on half the long-context training batches")
    comparison.add_argument("--mixed-writes", action="store_true",
                            help="compare all-write training with alternating masked and unmasked pairs")
    comparison.add_argument("--shared-address", action="store_true",
                            help="compare separate key and query maps with a shared trainable map")
    comparison.add_argument("--window-memory", action="store_true",
                            help="compare trainable-gate delta memory and bounded feature attention")
    parser.add_argument("--validation-only", action="store_true",
                        help="score the validation document during mechanism development")
    args = parser.parse_args()
    if args.updates <= 0 or args.snapshot_update <= 0:
        parser.error("training and snapshot updates must be positive")
    if args.long_filler <= 0:
        parser.error("--long-filler must be positive")
    if args.reuse_training_from is not None and not (args.reuse_training_from / "inputs.json").is_file():
        parser.error("--reuse-training-from requires a previous run with an input manifest")
    template = json.loads(args.paired_command.read_text())
    held_out = [Path(template[2]), Path(template[3]), *(
        Path(option.split("=", 1)[1]) for option in template[6:] if option.startswith("--test-extra=")
    )]
    try:
        training_books, held_out_books = describe_book_splits(args.training_books, held_out)
    except ValueError as exc:
        parser.error(str(exc))
    if args.shared_address:
        arms = ["learned-gate-diverse", "learned-gate-shared-address"]
    elif args.window_memory:
        arms = ["learned-gate-diverse", "attention-diverse"]
    elif args.mixed_filler:
        arms = ["learned-gate-diverse", "learned-gate-mixed-filler"]
    elif args.mixed_writes:
        arms = ["learned-gate-diverse", "learned-gate-mixed-writes"]
    elif args.write_rule:
        arms = ["learned-gate-diverse", "learned-gate-additive"]
    elif args.write_gate:
        arms = ["fixed-gate-diverse", "learned-gate-diverse"]
    elif args.unmasked_diverse:
        arms = ["masked-diverse", "unmasked-diverse"]
    else:
        arms = training_arms(addressed=args.addressed, masked_addressed=args.masked_addressed,
                             diverse=args.diverse, only_masked=args.only_masked)
    probes = {
        arm: readout_controls(
            arm, ablate_mask=args.ablate_mask, all_writes=args.all_writes or args.unmasked_diverse,
            empty_memory=args.empty_memory, query_controls=args.query_controls,
            filler_control=args.filler_control,
        )
        for arm in arms
    }
    manifest = {
        "binary_source": str(args.binary.resolve()),
        "checkpoint": describe_input(args.checkpoint),
        "paired_command": describe_input(args.paired_command),
        "training_books": training_books,
        "held_out_books": held_out_books,
        "updates": args.updates,
        "training_filler_tokens": [0, args.long_filler],
        "snapshot_update": args.snapshot_update,
        "arms": arms,
        "probes": {
            arm: [{"label": label, "flag": flag} for flag, label in controls]
            for arm, controls in probes.items()
        },
        "evaluation_split": "validation" if args.validation_only else "test",
    }
    args.output.mkdir()
    binary = args.output / "train_text"
    shutil.copy2(args.binary, binary)
    manifest["binary"] = describe_input(binary)
    (args.output / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    snapshot_runner = Path(__file__).with_name("paired_snapshot_generation.py")
    logs = {}
    residuals = []
    empty_residuals = []
    budgets = []
    probe_timings = []
    for arm in arms:
        archive = args.output / f"{arm}.nt"
        fit = [str(binary.resolve()), "--fit-needle-recall", str(args.checkpoint),
               str(archive), str(args.updates), arm]
        if args.long_filler != 32:
            fit.append(f"--long-filler={args.long_filler}")
        fit.extend(map(str, args.training_books))
        (args.output / f"{arm}-training.command.json").write_text(json.dumps(fit, indent=2) + "\n")
        log = args.output / f"{arm}-training.log"
        seconds = None
        if args.reuse_training_from is not None:
            seconds = reuse_completed_fit(args.reuse_training_from, arm, manifest, archive, log)
        reused = seconds is not None
        if not reused:
            started = time.monotonic()
            with log.open("w") as stream:
                subprocess.run(fit, stdout=stream, stderr=subprocess.STDOUT, check=True)
            seconds = time.monotonic() - started
        training_log = log.read_text()
        inputs = check_budget(training_log, args.updates, args.long_filler)
        if arm in ("learned-gate-mixed-writes", "learned-gate-mixed-filler"):
            groups, remainder = divmod(args.updates, 4)
            if arm == "learned-gate-mixed-filler":
                expected_masked = groups + int(remainder >= 2)
            else:
                expected_masked = 2 * groups + min(remainder, 2)
            if re.findall(r"^needle_masked_updates=(\d+)$", training_log, re.MULTILINE) != [str(expected_masked)]:
                raise ValueError("the mixed-write arm changed its masked update budget")
        if budgets and budgets[0][2] != inputs:
            raise ValueError("the needle arms used different input token budgets")
        receipt = {
            "fit_seconds": seconds,
            "archive_sha256": describe_input(archive)["sha256"],
            "log_sha256": describe_input(log)["sha256"],
            "reused_from": str(args.reuse_training_from.resolve()) if reused else None,
        }
        receipt_path = args.output / f"{arm}-training.result.json"
        temporary = receipt_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(receipt_path)
        budgets.append((arm, args.updates * 8, inputs, f"{seconds:.3f}", reused))
        probe = [sys.executable, snapshot_runner, args.paired_command]
        if args.validation_only:
            probe.append("--validation-only")
        controls = probes[arm]
        for flag, label in controls:
            result = args.output / label
            flags = [flag] if flag else []
            if flag == "--aligned-query":
                flags.append("--single-write")
            started = time.monotonic()
            subprocess.run([*probe, result, "--needle-recall", "--update", str(args.snapshot_update),
                            "--binary", binary, "--nerva-archive", archive,
                            *flags], check=True)
            probe_timings.append((label, f"{time.monotonic() - started:.3f}"))
            log_text = (result / "needle.log").read_text()
            logs[label] = log_text
            for prefix, filename, summarize_trace in (
                (GATE_PREFIX, "gate-summary.tsv", write_gate_summary),
                (STATE_PREFIX, "state-summary.tsv", write_state_summary),
            ):
                if any(line.startswith(prefix) for line in log_text.splitlines()):
                    with (result / filename).open("w") as stream:
                        summarize_trace(stream, log_text)
        ablation_label = f"{arm}-ablated"
        if ablation_label in logs:
            for flag, label in controls:
                if flag not in ("--ablate-archive", "--empty-memory"):
                    residuals.extend(
                        (label, *row) for row in ablation_residual(logs[label], logs[ablation_label])
                    )
        empty_label = f"{arm}-empty"
        if empty_label in logs:
            empty_residuals.extend(
                (arm, *row) for row in ablation_residual(logs[arm], logs[empty_label])
            )
    with (args.output / "comparison.tsv").open("w") as stream:
        write_report(stream, list(compare_readouts(logs)), multiple=True)
    with (args.output / "target-losses.tsv").open("w") as stream:
        write_target_losses(stream, logs)
    with (args.output / "training-budget.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("arm", "target_tokens", "input_tokens", "fit_seconds", "reused"))
        writer.writerows(budgets)
    with (args.output / "evaluation-time.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("readout", "elapsed_seconds"))
        writer.writerows(probe_timings)
    if residuals:
        with (args.output / "memory-residual.tsv").open("w") as stream:
            write_report(stream, residuals, multiple=True)
    if empty_residuals:
        with (args.output / "empty-memory-residual.tsv").open("w") as stream:
            write_report(stream, empty_residuals, multiple=True)


if __name__ == "__main__":
    main()
