"""Evaluate a recorded NERVA/Transformer pair after both checkpoints are published."""

import argparse
import json
import subprocess
import time
from pathlib import Path


def archives_for(command, step, *, final=False):
    if len(command) < 6 or command[5] != str(step):
        raise ValueError("evaluation command must target the requested update")
    paths = []
    for option in ("--reference-from=", "--transformer-resume-from="):
        matches = [arg.removeprefix(option) for arg in command if arg.startswith(option)]
        if len(matches) != 1:
            raise ValueError(f"evaluation command needs exactly one {option} archive")
        paths.append(Path(matches[0]))
    nerva, transformer = paths
    if final and "--paired-evaluation-only" not in command:
        raise ValueError("the final archive requires --paired-evaluation-only")
    if (nerva.name != "model.nt" or nerva.parent.name != f"validation-{step}"
            or (not final and not transformer.name.endswith(f".update-{step}"))):
        raise ValueError("archive paths must identify the same numbered update")
    return nerva, transformer


def ready(log, step, archives, *, final=False):
    lines = log.splitlines()
    if final:
        published = f"transformer_checkpoint={json.dumps(str(archives[1]), ensure_ascii=False)}"
        marker_seen = published in lines and any(
            line.startswith(f"full_validation_update={step} ") for line in lines
        )
    else:
        marker_seen = any(line.startswith(f"transformer_checkpoint_update={step} ") for line in lines)
    return marker_seen and all(archive.is_file() for archive in archives)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", type=Path, help="JSON argument array")
    parser.add_argument("training_log", type=Path)
    parser.add_argument("output_log", type=Path)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--final", action="store_true", help="use the final Transformer archive")
    parser.add_argument("--wait-seconds", type=float, default=0.0)
    args = parser.parse_args()
    if args.step <= 0 or args.wait_seconds < 0:
        parser.error("step must be positive and wait time must be nonnegative")
    command = json.loads(args.command.read_text())
    paths = archives_for(command, args.step, final=args.final)
    deadline = time.monotonic() + args.wait_seconds
    while not ready(args.training_log.read_text(), args.step, paths, final=args.final):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            parser.exit(1, f"Paired checkpoint {args.step} has not been published.\n")
        time.sleep(min(10, remaining))
    with args.output_log.open("x") as output:
        result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
