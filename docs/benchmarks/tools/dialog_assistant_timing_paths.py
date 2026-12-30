"""Trace the first feedback pulse and later forced-prefix decisions at trained timing."""

import argparse
from pathlib import Path

import dialog_assistant_feedback as feedback
import dialog_assistant_reading_steps as steps
import dialog_assistant_timing as timing

b, trainer = timing.b, timing.trainer
ARMS = tuple(timing.CLOCKS)[1:]


def verify_arm(record, arm):
    if (record["arm"], record["seed"]) != (arm, trainer.SEED) or record["meta"]["settings"] != list(
        map(str, timing.settings(arm, trainer.SEED))
    ):
        raise ValueError("unmatched clock, seed or training procedure")


def run(args):
    parts = b.reading.inventory(args.data)
    rows = feedback.panel()
    ports = trainer.expected_ports()
    known = None
    for arm in ARMS:
        filename = f"{arm}-{trainer.SEED}"
        model = b.read(args.archive / (filename + ".json.gz"))
        verify_arm(model, arm)
        path = (args.root or args.archive) / ("timing-paths-" + filename + ".json.gz")
        if args.root and not path.exists():
            if not args.binary:
                raise ValueError("original binary required")
            net = args.root / filename
            b.save(
                path,
                {
                    "pulse": feedback.capture(model, net, args.binary, rows),
                    "reading": steps.capture(model, args.binary, net, parts),
                },
            )
        obs = b.read(path)
        counts = feedback.report(obs["pulse"], model, rows)
        t = 2 + timing.CLOCKS[arm][1]
        print(arm, "second at", t, "changes", counts[t, "different"], counts[t, "winner"])
        result, layout = steps.decode(obs["reading"], model, parts, ports)
        if known is not None and layout != known:
            raise ValueError("different port map")
        known = layout
        steps.show(arm, result, ports)
        steps.numbers(arm, result, parts, ports)
        print("costs", arm, obs["reading"]["costs"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    run(cli.parse_args())
