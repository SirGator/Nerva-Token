"""Follow and audit paired train_text jobs without loading their models."""

import argparse
import json
from pathlib import Path
import re
import tempfile
import time


def process_identity(pid):
    try:
        # The command name may contain spaces and parentheses.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if fields[0] in ("Z", "X") else fields[19]


def assignments(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def read_log(path):
    parsed = {"updates": [], "paired": [], "validation": [], "metrics": {}, "documents": []}
    document = re.compile(r'^full_document="(.*?)" predictions=(\d+) nerva=([\d.]+) '
                          r'transformer=([\d.]+) bigram=([\d.]+)$')
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            if line.startswith("update="):
                parsed["updates"].append(int(assignments(line)["update"]))
            elif line.startswith("paired_update_budget="):
                parsed["paired"].append({key: int(value) for key, value in assignments(line).items()})
            elif line.startswith("validation_update="):
                point = assignments(line)
                parsed["validation"].append({"update": int(point["validation_update"]),
                                             "nerva": float(point["nerva"]), "transformer": float(point["transformer"])})
            elif match := document.fullmatch(line.rstrip("\n")):
                name, count, nerva, transformer, bigram = match.groups()
                parsed["documents"].append({"file": name, "predictions": int(count), "nerva": float(nerva),
                                            "transformer": float(transformer), "bigram": float(bigram)})
            else:
                key, _, value = line.strip().partition("=")
                if key in {"validation_after", "test_after", "transformer_validation_after",
                           "transformer_test_after", "train_seconds", "transformer_train_seconds"}:
                    parsed["metrics"][key] = float(value)
    return parsed


def training_throughput(paired):
    """Report interval throughput from cumulative training-only timers."""
    intervals = []
    previous_predictions = 0
    previous_time = {"nerva": 0, "transformer": 0}
    for row in paired:
        predictions = row["nerva_predictions"]
        count = predictions - previous_predictions
        interval = {"update": row["paired_update_budget"], "predictions_per_model": count}
        for model in previous_time:
            milliseconds = row[f"{model}_milliseconds"]
            elapsed = milliseconds - previous_time[model]
            if elapsed < 0:
                raise ValueError(f"{model}: cumulative training time decreased")
            interval[f"{model}_tokens_per_second"] = count * 1000 / elapsed if elapsed else None
            previous_time[model] = milliseconds
        previous_predictions = predictions
        intervals.append(interval)
    return intervals


def training_time_caps(paired, validation):
    """Match each measured NERVA validation point to the latest reference within its time cap."""
    losses = {row["update"]: row for row in validation}
    points = [row for row in paired if row["paired_update_budget"] in losses]
    matches = []
    for nerva in points:
        cap = nerva["nerva_milliseconds"]
        reference = next((row for row in reversed(points) if row["transformer_milliseconds"] <= cap), None)
        if reference is None:
            continue
        def describe(row, model):
            update = row["paired_update_budget"]
            return {
                "update": update,
                "milliseconds": row[f"{model}_milliseconds"],
                "predictions": row[f"{model}_predictions"],
                "validation_loss": losses[update][model],
            }
        matches.append({"cap_milliseconds": cap, "nerva": describe(nerva, "nerva"),
                        "transformer": describe(reference, "transformer")})
    return matches


def audit(log, run, transformer, updates):
    report = read_log(log)
    if not report["updates"] or report["updates"][-1] != updates:
        raise ValueError(f"{run}: did not reach expected update {updates}")
    paired = report["paired"]
    if not paired or paired[-1]["paired_update_budget"] != updates:
        raise ValueError(f"{run}: terminal paired budget missing")
    if any(row["nerva_predictions"] != row["transformer_predictions"]
           or row["nerva_start"] != row["transformer_start"] for row in paired):
        raise ValueError(f"{run}: paired training budgets differ")
    initial_update = paired[0]["nerva_start"]
    previous_update = initial_update
    predictions_per_update = None
    for row in paired:
        update = row["paired_update_budget"]
        predictions = row["nerva_predictions"]
        if row["nerva_start"] != initial_update or update <= previous_update:
            raise ValueError(f"{run}: inconsistent paired update sequence")
        elapsed_updates = update - initial_update
        rate, remainder = divmod(predictions, elapsed_updates)
        if rate <= 0 or remainder or (predictions_per_update is not None and rate != predictions_per_update):
            raise ValueError(f"{run}: inconsistent paired predictions per update")
        predictions_per_update = rate
        previous_update = update
    for key in ("validation_after", "test_after", "transformer_validation_after", "transformer_test_after"):
        value = report["metrics"].get(key)
        if value is None or value < 0 or value == float("inf") or value != value:
            raise ValueError(f"{run}: invalid or missing {key}")
    archives = (run / "model.nt", run / "training.nt", transformer)
    if any(not archive.is_file() or archive.stat().st_size == 0 for archive in archives):
        raise ValueError(f"{run}: incomplete terminal archives")
    del report["updates"]
    return report | {"status": "verified", "run": str(run), "log": str(log), "expected_updates": updates,
                     "predictions_per_update": predictions_per_update,
                     "training_throughput": training_throughput(paired),
                     "training_time_caps": training_time_caps(paired, report["validation"]),
                     "paired_training_predictions_per_model": paired[-1]["nerva_predictions"],
                     "artifacts": {str(archive): archive.stat().st_size for archive in archives}}


def save_report(output, report):
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("log", "run", "transformer", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--follow-pid", type=int)
    args = parser.parse_args()
    if args.updates <= 0 or (args.follow_pid is not None and args.follow_pid <= 0):
        parser.error("use positive update and process numbers")
    if args.follow_pid is not None:
        identity = process_identity(args.follow_pid)
        previous = None
        while identity is not None and process_identity(args.follow_pid) == identity:
            report = read_log(args.log)
            progress = report["paired"][-1] if report["paired"] else None
            if progress != previous:
                save_report(args.report, {"status": "running", "run": str(args.run),
                                          "expected_updates": args.updates, "paired": progress,
                                          "training_throughput": training_throughput(report["paired"])})
                previous = progress
            time.sleep(20)
    try:
        final = audit(args.log, args.run, args.transformer, args.updates)
    except (ValueError, KeyError, OSError) as exc:
        save_report(args.report, {"status": "failed", "run": str(args.run), "error": str(exc)})
        raise SystemExit(str(exc))
    save_report(args.report, final)
    print(f"{args.run.name}: verified {args.updates} updates")


if __name__ == "__main__":
    main()
