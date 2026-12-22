"""Run an alternating CUDA replay benchmark and check archive equivalence."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import subprocess


def fingerprint(path):
    if path.stat().st_size == 0:
        raise ValueError(f"empty artifact: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measure(command, directory, expected):
    directory.with_suffix(".command.json").write_text(json.dumps(command, indent=2) + "\n")
    with directory.with_suffix(".log").open("w") as log, directory.with_suffix(".err").open("w") as err:
        subprocess.run(command, stdout=log, stderr=err, check=True)
    rows = list(csv.DictReader(io.StringIO(directory.with_suffix(".log").read_text()), delimiter="\t"))
    if len(rows) != 1 or int(rows[0]["targets"]) != expected:
        raise ValueError(f"invalid target budget: {directory}")
    loss, seconds = (float(rows[0][field]) for field in ("loss", "seconds"))
    if not math.isfinite(loss) or loss < 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"invalid benchmark metrics: {directory}")
    return {"loss": loss, "seconds": seconds,
            "artifacts": {name: fingerprint(directory / name) for name in ("model.nt", "training.nt")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "checkpoint", "document", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rounds", default=2, type=int)
    parser.add_argument("--segment", default=12, type=int)
    parser.add_argument("--targets", default=256, type=int)
    parser.add_argument("offsets", type=int, nargs="+")
    args = parser.parse_args()
    if min(args.rounds, args.segment, args.targets) <= 0 or min(args.offsets) < 0:
        parser.error("use positive rounds, segment and targets, and nonnegative offsets")
    binaries = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    inputs = {"checkpoint": args.checkpoint.resolve(), "document": args.document.resolve(), **binaries}
    hashes = {name: fingerprint(path) for name, path in inputs.items()}
    args.output.mkdir()
    expected = args.targets * len(args.offsets)
    report = {"status": "running", "inputs_sha256": hashes, "targets_per_update": expected, "pairs": []}
    report_file = args.output / "report.json"
    report_file.write_text(json.dumps(report, indent=2) + "\n")
    for index in range(args.rounds):
        names = list(binaries) if index % 2 == 0 else list(reversed(binaries))
        pair = {}
        for name in names:
            directory = args.output / f"{index + 1}-{name}"
            command = [str(binaries[name]), "--profile-cuda-replay", str(inputs["checkpoint"]),
                       str(inputs["document"]), str(directory), str(args.segment),
                       str(args.targets), *map(str, args.offsets)]
            try:
                pair[name] = measure(command, directory, expected)
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                report.update(status="failed", failed_round=index + 1, failed_arm=name,
                              partial_pair=pair, error=str(error))
                report_file.write_text(json.dumps(report, indent=2) + "\n")
                raise SystemExit(f"pair {index + 1} {name} failed, see {report_file}") from error
        pair["equivalent"] = all(pair["baseline"][key] == pair["candidate"][key]
                                 for key in ("loss", "artifacts"))
        report["pairs"].append(pair)
        if not pair["equivalent"]:
            report.update(status="failed", failed_round=index + 1)
        report_file.write_text(json.dumps(report, indent=2) + "\n")
        if not pair["equivalent"]:
            raise SystemExit(f"pair {index + 1} differs, see {report_file}")
    report["status"] = "verified"
    report["median_seconds"] = {
        name: statistics.median(pair[name]["seconds"] for pair in report["pairs"]) for name in binaries
    }
    report_file.write_text(json.dumps(report, indent=2) + "\n")
    print(report["median_seconds"])


if __name__ == "__main__":
    main()
