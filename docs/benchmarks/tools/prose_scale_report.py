"""Audit the Small-scale GPU pilot, checkpoint replay, and CPU comparison."""

import argparse
import hashlib
import re
from pathlib import Path

from prose_update_budget import check, metric, write_table

RUNS = (
    ("small-gpu-dense-17", 0, 8, "cuda"),
    ("small-cpu-resume-17", 8, 16, "cpu"),
    ("small-gpu-resume-17", 8, 16, "cuda"),
    ("small-gpu-128-17", 8, 128, "cuda"),
)
UPDATE = re.compile(r"^update=(\d+) train_loss=([\d.]+)$", re.M)
NERVA_TEST = re.compile(
    r'^full_document="([^"]+)" predictions=(\d+) nerva=([\d.]+) '
    r'(?:transformer=([\d.]+) )?bigram=([\d.]+)$', re.M
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    logs = {}
    timings, losses, artifacts = [], [], []
    expected = {}
    for run, start, end, backend in RUNS:
        path = args.corpus / f"{run}.log"
        log = path.read_text()
        logs[run] = dict(UPDATE.findall(log))
        check("training_context=256 batch_size=2 predictions_per_update=512" in log
              and "vocab=4096 train_tokens=1181065 " in log
              and "synapses_embedding_head=994464 " in log, f"{run}: wrong model or training budget")
        check(("backend=cuda device=0" in log) == (backend == "cuda"), f"{run}: backend differs")
        check(int(metric(log, "resumed_after_update")) == start if start else
              "resumed_after_update" not in log, f"{run}: resume boundary differs")
        check(str(end) in logs[run], f"{run}: training is incomplete")
        check(("transformer_parameters=994384 " in log) == (run in (RUNS[0][0], RUNS[3][0])),
              f"{run}: Transformer reference differs")
        seconds = float(metric(log, "train_seconds"))
        predictions = (end - start) * 512
        timings.append((run, backend, start, end, predictions, f"{seconds:.3f}", f"{predictions / seconds:.2f}"))
        documents = NERVA_TEST.findall(log)
        check([Path(row[0]).stem for row in documents] == ["pg55", "pg16"], f"{run}: wrong test books")
        for document, tokens, nerva, transformer, bigram in documents:
            book = Path(document).stem
            check(expected.setdefault(book, (tokens, bigram)) == (tokens, bigram), f"{run}: test targets differ")
            losses.append((run, book, tokens, nerva, transformer or "-", bigram))
        for filename in ("model.nt", "training.nt"):
            archive = args.corpus / run / filename
            payload = archive.read_bytes()
            artifacts.append((run, filename, len(payload), hashlib.sha256(payload).hexdigest()))
    _, cpu, gpu, resumed = (values[0] for values in RUNS)
    check(logs[cpu] == logs[gpu], "CPU and CUDA logged training losses differ")
    check(all(logs[gpu][step] == logs[resumed][step] for step in logs[gpu]),
          "restarted CUDA fits differ at common update boundaries")
    for book in expected:
        comparison = {row[0]: float(row[3]) for row in losses if row[1] == book}
        check(abs(comparison[cpu] - comparison[gpu]) <= 1e-5,
              f"{book}: CPU and CUDA exported losses differ")
    prefix = "text-pilot-gutenberg-scale-small"
    write_table(args.reports / f"{prefix}-training.tsv",
                "run backend start end predictions train_seconds predictions_per_second".split(), timings)
    write_table(args.reports / f"{prefix}-loss.tsv",
                "run book predictions nerva_nats_per_token transformer_nats_per_token bigram_nats_per_token".split(),
                losses)
    write_table(args.reports / f"{prefix}-artifacts.tsv", "run archive bytes sha256".split(), artifacts)
    for row in timings:
        print(*row)


if __name__ == "__main__":
    main()
