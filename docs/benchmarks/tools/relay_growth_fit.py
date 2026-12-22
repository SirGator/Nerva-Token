"""Compare early and delayed structural changes with a matched final graph size."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess

from associative_write_fit import TEST, TRAIN, VALIDATION
from routing_budget_audit import score
from routing_budget_fit import TARGETS_PER_UPDATE


def run(binary, corpus, output, label, checkpoint, at, updates, prune, save_training):
    if at == 0:
        arm = "control"
        flag = None
        event = None
    elif prune is None:
        arm = "growth"
        flag = f"--grow-at={at}"
        event = f"growth_update={at} added_neurons=1 added_synapses=2"
    else:
        arm = "prune"
        flag = f"--prune-at={at}:{prune}"
        event = f"prune_update={at} removed_synapses={prune}"
    stem = output / f"{label}-{arm}{at}"
    model = stem.with_suffix(".nt")
    training_model = stem.with_name(f"{stem.name}-training").with_suffix(".nt")
    export = [f"--training-export={training_model}"] if save_training else []
    command = [binary, "--fit-halting-depth", checkpoint, model, str(updates), "full",
               *export, *([flag] if flag else []), *(corpus / book for book in TRAIN)]
    stem.with_suffix(".command.txt").write_text("\n".join(map(str, command)) + "\n")
    log = stem.with_suffix(".log")
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{label}/{arm}{at}: training failed, see {log}")
    if save_training and (not training_model.is_file() or training_model.stat().st_size == 0):
        raise ValueError(f"{label}/{arm}{at}: missing training checkpoint")
    records = log.read_text().splitlines()
    targets = updates * TARGETS_PER_UPDATE
    if ((event is not None and event not in records)
            or f"updates={updates} targets={targets} minimum_depth_targets=0 max_steps=2" not in records):
        raise ValueError(f"{label}: unexpected structural change or training budget")
    work = next((line for line in records if line.startswith("training_edge_slots=")), None)
    if work is None:
        raise ValueError(f"{label}: missing training cost record")
    costs = dict(field.split("=", 1) for field in work.split())
    rows = score(binary, model, corpus, ("archive",), (VALIDATION, *TEST), stem.with_suffix(".tsv"))
    return [row | costs for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("models", nargs="+", metavar="LABEL=CHECKPOINT")
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--delayed", type=int, default=16)
    parser.add_argument("--prune", type=int, help="remove this many synapses instead of adding a relay")
    parser.add_argument("--control", choices=("include", "only"), help="run the unchanged-topology control")
    parser.add_argument("--save-training", action="store_true", help="retain resumable checkpoints alongside inference archives")
    args = parser.parse_args()
    if args.prune is not None and args.prune <= 0:
        parser.error("--prune must be positive")
    models = {}
    for value in args.models:
        label, separator, path = value.partition("=")
        if not separator or not label.isalnum() or label in models or not path:
            parser.error(f"invalid model identity {value!r}")
        models[label] = Path(path)
    if args.control != "only" and not 1 < args.delayed < args.updates:
        parser.error("the delayed structural change must occur after update 1 and before the final update")
    if args.updates <= 0:
        parser.error("--updates must be positive")
    timings = {"include": (0, 1, args.delayed), "only": (0,)}.get(args.control, (1, args.delayed))
    args.output.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool, (args.output / "summary.tsv").open("w") as stream:
        update_field = "growth_update" if args.prune is None else "prune_update"
        fields = ("model", update_field, "updates", "train_targets", "split", "document",
                  "targets", "steps", "aggregated_edges", "loss", "seconds",
                  "training_edge_slots", "training_seconds")
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        jobs = {(label, at): pool.submit(run, args.binary.resolve(), args.corpus, args.output, label,
                                       models[label], at, args.updates, args.prune, args.save_training)
                for label, at in product(models, timings)}
        reference = {}
        for (label, at), job in jobs.items():
            for row in job.result():
                key = label, row["document"], at == 0
                work = tuple(row[field] for field in ("targets", "steps", "aggregated_edges"))
                if reference.setdefault(key, work) != work:
                    raise ValueError(f"{label}: structural schedules produced different inference work")
                row.pop("budget")
                writer.writerow(row | {"model": label, update_field: at, "updates": args.updates,
                                       "train_targets": args.updates * TARGETS_PER_UPDATE,
                                       "split": "validation" if row["document"] == VALIDATION else "test"})
            stream.flush()


if __name__ == "__main__":
    main()
