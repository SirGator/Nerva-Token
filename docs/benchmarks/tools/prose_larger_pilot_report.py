"""Audit the Medium and Large pilot logs and record the produced archives."""

import argparse
import csv
import hashlib
from pathlib import Path

from prose_scale_report import NERVA_TEST
from prose_update_budget import check, metric, write_table

RUNS = (
    ("medium-gpu-17", "Medium", 5001712, 4, 512, .02),
    ("medium-gpu-head002-17", "Medium", 5001712, 16, 512, .002),
    ("large-gpu-head002-17", "Large", 20002992, 1, 256, .002),
)


def validation(path):
    with path.open() as stream:
        row, = csv.DictReader(stream, delimiter="\t")
    check(int(row["predicted_tokens"]) == 4217, f"{path}: validation targets differ")
    return float(row["nats_per_token"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    rows, losses, artifacts = [], [], []
    for run, size, parameters, updates, batch, rate in RUNS:
        log = (args.corpus / f"{run}.log").read_text()
        check("vocab=4096 train_tokens=1181065 " in log and "backend=cuda device=0" in log
              and f"synapses_embedding_head={parameters} " in log
              and f"predictions_per_update={batch}" in log
              and "training_context=256 " in log
              and f"head_lr={rate}" in log and f"update={updates} " in log,
              f"{run}: unexpected training setup")
        if size == "Medium":
            check("transformer_parameters=5001536 " in log, f"{run}: comparator differs")
        seconds = float(metric(log, "train_seconds"))
        initial = metric(log, "validation_before")
        final = metric(log, "validation_after")
        rows.append((run, size, parameters, 5001536 if size == "Medium" else "-",
                     updates, batch, rate, f"{seconds:.3f}", initial, final))
        documents = NERVA_TEST.findall(log)
        if size == "Medium":
            check([(Path(row[0]).stem, row[1]) for row in documents] ==
                  [("pg55", "3961"), ("pg16", "4096")], f"{run}: test target counts differ")
        for document, tokens, nerva, transformer, bigram in documents:
            losses.append((run, Path(document).stem, tokens, nerva, transformer or "-", bigram))
        for filename in ("model.nt", "training.nt"):
            archive = args.corpus / run / filename
            payload = archive.read_bytes()
            artifacts.append((run, filename, len(payload), hashlib.sha256(payload).hexdigest()))
    rates = [
        (.02, validation(args.corpus / "medium-gpu-17-full-validation.tsv")),
        (.002, validation(args.corpus / "medium-gpu-head002-4-17-full-validation.tsv")),
    ]
    prefix = "text-pilot-gutenberg-scale-larger"
    write_table(args.reports / f"{prefix}-training.tsv",
                ("run size nerva_parameters transformer_parameters updates predictions_per_update "
                 "head_lr train_seconds validation_before validation_after").split(), rows)
    write_table(args.reports / f"{prefix}-test.tsv",
                ("run book predictions nerva_nats_per_token transformer_nats_per_token "
                 "bigram_nats_per_token").split(), losses)
    write_table(args.reports / f"{prefix}-medium-head-rates.tsv",
                "head_lr validation_nats_per_token_after_4_updates".split(), rates)
    write_table(args.reports / f"{prefix}-artifacts.tsv", "run archive bytes sha256".split(), artifacts)


if __name__ == "__main__":
    main()
