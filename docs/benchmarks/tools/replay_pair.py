"""Run an alternating CUDA replay benchmark and check archive equivalence."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys


def fingerprint(path):
    if path.stat().st_size == 0:
        raise ValueError(f"empty artifact: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


PHASE_GROUPS = (
    ("preparation", "accumulation", "gradient_preparation", "optimizer"),
    ("initial_forward", "replay_forward", "replay_backward"),
)


def parse_phases(log, seconds):
    phases = {}
    for line in log.splitlines():
        fields = line.split()
        if not fields or not any(fields[0].startswith(f"{group[0]}=") for group in PHASE_GROUPS):
            continue
        values = dict(field.split("=", 1) for field in fields)
        if tuple(values) not in PHASE_GROUPS or phases.keys() & values.keys():
            raise ValueError("invalid or duplicate replay phase fields")
        phases.update((name, float(value)) for name, value in values.items())
    if any(not math.isfinite(value) or value < 0 for value in phases.values()):
        raise ValueError("invalid replay phase duration")
    for group, limit in zip(PHASE_GROUPS, (seconds, phases.get("accumulation"))):
        if group[0] in phases and (limit is None or sum(phases[name] for name in group) > limit + 0.0001):
            raise ValueError("replay phase times exceed their enclosing interval")
    return phases


def parse_tape_payload(log):
    fields = ("replay_recorded_steps", "peak_replay_edge_field_bytes")
    records = [line.split() for line in log.splitlines() if line.startswith(f"{fields[0]}=")]
    if not records:
        return {}
    if len(records) != 1:
        raise ValueError("duplicate replay tape payload")
    values = dict(field.split("=", 1) for field in records[0])
    if tuple(values) != fields or any(not value.isascii() or not value.isdecimal() for value in values.values()):
        raise ValueError("invalid replay tape payload")
    return {name: int(values[name]) for name in fields}


def update_losses(log, updates, targets):
    records = [dict(field.split("=", 1) for field in line.split())
               for line in log.splitlines() if line.startswith("replay_update=")]
    if not records and updates == 1:
        return []
    if len(records) != updates:
        raise ValueError("incomplete replay update sequence")
    losses = []
    for index, record in enumerate(records, 1):
        loss = float(record["loss"])
        if (int(record["replay_update"]) != index or int(record["targets"]) != targets
                or not math.isfinite(loss) or loss < 0):
            raise ValueError("invalid replay update record")
        losses.append(loss)
    return losses


def measure(command, directory, expected, updates=1):
    directory.with_suffix(".command.json").write_text(json.dumps(command, indent=2) + "\n")
    peak_rss = None
    with directory.with_suffix(".log").open("w") as log, directory.with_suffix(".err").open("w") as err:
        with subprocess.Popen(command, stdout=log, stderr=err) as process:
            if sys.platform.startswith("linux"):
                _, status, usage = os.wait4(process.pid, 0)
                process.returncode = os.waitstatus_to_exitcode(status)
                peak_rss = usage.ru_maxrss * 1024
            else:
                process.wait()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
    rows = list(csv.DictReader(io.StringIO(directory.with_suffix(".log").read_text()), delimiter="\t"))
    if len(rows) != 1 or int(rows[0]["targets"]) != expected:
        raise ValueError(f"invalid target budget: {directory}")
    loss, seconds = (float(rows[0][field]) for field in ("loss", "seconds"))
    if not math.isfinite(loss) or loss < 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"invalid benchmark metrics: {directory}")
    result = {"loss": loss, "seconds": seconds,
              "artifacts": {name: fingerprint(directory / name) for name in ("model.nt", "training.nt")}}
    if peak_rss is not None:
        result["peak_host_rss_bytes"] = peak_rss
    log = directory.with_suffix(".err").read_text()
    losses = update_losses(log, updates, expected // updates)
    if losses:
        result["update_losses"] = losses
    phases = parse_phases(log, seconds)
    if phases:
        result["phases"] = phases
    result.update(parse_tape_payload(log))
    return result


def equivalent_runs(baseline, candidate):
    keys = ["loss", "update_losses", "artifacts"]
    if "replay_recorded_steps" in baseline and "replay_recorded_steps" in candidate:
        keys.append("replay_recorded_steps")
    return all(baseline.get(key) == candidate.get(key) for key in keys)


def save_report(path, report):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(path)


def validation_loss(log, targets):
    rows = list(csv.DictReader(io.StringIO(log), delimiter="\t"))
    if len(rows) != 1 or rows[0]["budget"] != "archive" or int(rows[0]["targets"]) != targets:
        raise ValueError("validation did not score the requested archive and target count")
    loss = float(rows[0]["loss"])
    if not math.isfinite(loss) or loss < 0:
        raise ValueError("invalid validation loss")
    return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "checkpoint", "document", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rounds", default=2, type=int)
    parser.add_argument("--segment", default=12, type=int)
    parser.add_argument("--candidate-segment", type=int)
    parser.add_argument("--updates", default=1, type=int)
    parser.add_argument("--window-batches", nargs=2, type=int, metavar=("BASELINE", "CANDIDATE"),
                        help="partition the same offsets into per-update groups for a throughput comparison")
    parser.add_argument("--validation", type=Path, help="held-out text scored after the timing pairs")
    parser.add_argument("--validation-targets", default=512, type=int)
    parser.add_argument("--targets", default=256, type=int)
    parser.add_argument("offsets", type=int, nargs="+")
    args = parser.parse_args()
    candidate_segment = args.segment if args.candidate_segment is None else args.candidate_segment
    if min(args.rounds, args.segment, candidate_segment, args.targets, args.updates, args.validation_targets) <= 0 or min(args.offsets) < 0:
        parser.error("use positive rounds, segment and targets, and nonnegative offsets")
    if args.window_batches and (args.updates != 1 or any(
        batch <= 0 or len(args.offsets) % batch for batch in args.window_batches
    )):
        parser.error("--window-batches requires positive divisors of the offset count and derives update counts")
    binaries = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    inputs = {"checkpoint": args.checkpoint.resolve(), "document": args.document.resolve(), **binaries}
    hashes = {name: fingerprint(path) for name, path in inputs.items()}
    if args.validation is not None:
        hashes["validation"] = fingerprint(args.validation)
        if hashes["validation"] == hashes["document"]:
            parser.error("validation and training documents must have different contents")
    args.output.mkdir()
    expected = args.targets * len(args.offsets)
    segments = {"baseline": args.segment, "candidate": candidate_segment}
    report = {"status": "running", "inputs_sha256": hashes, "targets_per_update": expected,
              "updates_per_run": args.updates, "segments": segments, "pairs": []}
    batches = dict(zip(binaries, args.window_batches)) if args.window_batches else {}
    if batches:
        del report["targets_per_update"], report["updates_per_run"]
        report.update(comparison="throughput", offsets=args.offsets, targets_per_run=expected,
                      windows_per_update=batches,
                      updates_per_run={name: len(args.offsets) // size for name, size in batches.items()})
    else:
        report["comparison"] = "equivalence"
    report_file = args.output / "report.json"
    save_report(report_file, report)
    for index in range(args.rounds):
        names = list(binaries) if index % 2 == 0 else list(reversed(binaries))
        pair = {}
        for name in names:
            directory = args.output / f"{index + 1}-{name}"
            updates = len(args.offsets) // batches[name] if batches else args.updates
            update_flags = [] if updates == 1 else [f"--updates={updates}"]
            if batches:
                update_flags.append(f"--windows-per-update={batches[name]}")
            command = [str(binaries[name]), "--profile-cuda-replay", str(inputs["checkpoint"]),
                       str(inputs["document"]), str(directory), str(segments[name]),
                       str(args.targets), *update_flags, *map(str, args.offsets)]
            report.update(current_round=index + 1, current_arm=name, partial_pair=pair)
            save_report(report_file, report)
            try:
                pair[name] = measure(command, directory, expected if batches else expected * updates, updates)
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                report.update(status="failed", failed_round=index + 1, failed_arm=name,
                              partial_pair=pair, error=str(error))
                save_report(report_file, report)
                raise SystemExit(f"pair {index + 1} {name} failed, see {report_file}") from error
        if not batches:
            pair["equivalent"] = equivalent_runs(pair["baseline"], pair["candidate"])
        report["pairs"].append(pair)
        for field in ("current_round", "current_arm", "partial_pair"):
            del report[field]
        if not pair.get("equivalent", True):
            report.update(status="failed", failed_round=index + 1)
        save_report(report_file, report)
        if not pair.get("equivalent", True):
            raise SystemExit(f"pair {index + 1} differs, see {report_file}")
    if args.validation is not None:
        report["status"] = "validating"
        report["validation"] = {"targets": args.validation_targets, "context": args.targets, "arms": []}
        save_report(report_file, report)
        for index in range(args.rounds):
            for name in binaries:
                directory = args.output / f"{index + 1}-{name}"
                command = [str(binaries[name]), "--score-routing-budget", str(directory / "model.nt"),
                           str(args.targets), str(args.validation_targets), "archive", str(args.validation.resolve())]
                log = directory.with_suffix(".validation.tsv")
                try:
                    output = subprocess.check_output(command, text=True)
                    log.write_text(output)
                    loss = validation_loss(output, args.validation_targets)
                except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                    report.update(status="failed", failed_round=index + 1, failed_arm=name, error=str(error))
                    save_report(report_file, report)
                    raise SystemExit(f"validation failed, see {report_file}") from error
                report["validation"]["arms"].append({"round": index + 1, "arm": name, "loss": loss})
                save_report(report_file, report)
    report["status"] = "verified"
    report["median_seconds"] = {
        name: statistics.median(pair[name]["seconds"] for pair in report["pairs"]) for name in binaries
    }
    for name in binaries:
        memory = [pair[name].get("peak_host_rss_bytes") for pair in report["pairs"]]
        if all(value is not None for value in memory):
            report.setdefault("median_peak_host_rss_bytes", {})[name] = statistics.median(memory)
        phases = [pair[name].get("phases", {}) for pair in report["pairs"]]
        common = set.intersection(*(set(phase) for phase in phases))
        if common:
            report.setdefault("median_phase_seconds", {})[name] = {
                phase: statistics.median(sample[phase] for sample in phases) for phase in sorted(common)
            }
    save_report(report_file, report)
    print(report["median_seconds"])


if __name__ == "__main__":
    main()
