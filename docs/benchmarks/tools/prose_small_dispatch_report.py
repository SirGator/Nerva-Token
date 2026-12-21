"""Audit matched CPU and CUDA continuations of the Small-model checkpoint."""

import argparse
import hashlib
from pathlib import Path
from statistics import median

from prose_scale_report import NERVA_TEST
from prose_update_budget import check, metric, write_table

GPU_RUNS = tuple(
    (path, arm)
    for paths, arm in (
        (("base-1", "base-2", "base-3"), "baseline"),
        (("packed-1", "packed-2", "packed-3"), "packed_upload"),
        (("row-1", "row-2", "row-3"), "packed_upload_and_contiguous_gradient"),
    )
    for path in paths
)
CPU_RUNS = (("baseline-cpu", "baseline"), ("row-major-cpu", "contiguous_gradient"))


def audit(work, backend, runs):
    reference = None
    rows = []
    for path, arm in runs:
        directory = work / path
        log = (directory / "train.log").read_text()
        check("training_context=256 batch_size=2 predictions_per_update=512" in log
              and "vocab=4096 train_tokens=1181065 " in log
              and "synapses_embedding_head=994464 " in log
              and "resumed_after_update=8" in log
              and "update=16 " in log, f"{path}: wrong Small training continuation")
        check(("backend=cuda device=0" in log) == (backend == "cuda"), f"{path}: wrong backend")
        loss = {Path(document).stem: float(score)
                for document, _, score, _, _ in NERVA_TEST.findall(log)}
        check(set(loss) == {"pg55", "pg16"}, f"{path}: incomplete test loss")
        hashes = tuple(hashlib.sha256((directory / "model" / name).read_bytes()).hexdigest()
                       for name in ("model.nt", "training.nt"))
        if reference is None:
            reference = (loss, hashes)
        check((loss, hashes) == reference, f"{path}: checkpoint or loss differs within backend")
        seconds = float(metric(log, "train_seconds"))
        rows.append((backend, arm, path, 4096, f"{seconds:.3f}", f"{4096 / seconds:.2f}", *hashes))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    rows = audit(args.work, "cuda", GPU_RUNS) + audit(args.work, "cpu", CPU_RUNS)
    write_table(args.reports / "text-pilot-gutenberg-scale-small-dispatch.tsv",
                ("backend arm run predictions train_seconds predictions_per_second "
                 "inference_sha256 training_sha256").split(), rows)
    for backend, arm in sorted({(row[0], row[1]) for row in rows}):
        times = [float(row[4]) for row in rows if row[:2] == (backend, arm)]
        seconds = median(times)
        print(backend, arm, f"{seconds:.3f} s", f"{4096 / seconds:.2f} predictions/s")


if __name__ == "__main__":
    main()
