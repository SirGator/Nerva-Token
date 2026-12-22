"""Run the controlled query-order experiment and validate the full result grid."""

import argparse
import csv
from itertools import permutations, product
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

SEEDS = (7, 29, 71)
ARMS = ("backbone", "ordered", "learned", "keyed")
SPLITS = (("validation", 4), ("validation", 16), ("test", 16), ("test", 64), ("test", 1024))
ORDERS = tuple("".join(order) for order in permutations("012"))


def audit(source):
    expected = {(seed, arm, split, gap, order)
                for seed, arm, (split, gap), order in product(SEEDS, ARMS, SPLITS, ORDERS)}
    summary = {}
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            seed, arm, split, gap, order = (
                int(row["seed"]), row["arm"], row["split"], int(row["gap"]), row["relative_order"]
            )
            key = (seed, arm, split, gap, order)
            if key not in expected:
                raise ValueError(f"duplicate or unexpected result {key}")
            expected.remove(key)
            updates, targets, cases = (int(row[k]) for k in ("updates", "train_targets", "cases"))
            if (updates, targets, cases) != (192, 18_432, 144):
                raise ValueError(f"unexpected training or evaluation budget for {key}")
            exact, replaced, preserved = (int(row[k]) for k in (
                "session_joint_exact", "session_replaced_correct", "session_preserved_correct",
            ))
            if not (0 <= exact <= replaced <= cases and 2 * exact <= preserved <= 2 * cases):
                raise ValueError(f"inconsistent accuracy counts for {key}")
            if split == "test" and gap == 1024:
                summary.setdefault((arm, order), []).append(exact)
    if expected:
        raise ValueError(f"missing {len(expected)} result rows")
    return summary



def audit_session_update(source, rewrite_gap=0, *, rewrite_gaps=None, filler="repeat", query_marker=False, reset_backbone=False, memory_only=False, train_rewrites=False, mixed_training=False, exact_write=False):
    delays = (rewrite_gap,) if rewrite_gaps is None else rewrite_gaps
    expected = {(seed, arm, split, gap, delay, write)
                for seed, arm, (split, gap), delay, write in product(SEEDS, ARMS, SPLITS, delays, ("same", "changed"))}
    before_counts = {}
    reset_counts = {}
    summary = {}
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            seed, arm, split, gap, write = (
                int(row["seed"]), row["arm"], row["split"], int(row["gap"]), row["write"]
            )
            if row.get("filler", "repeat") != filler:
                raise ValueError(f"unexpected filler for {seed}/{arm}/{split}/{gap}")
            if row.get("query_marker", "false") != str(query_marker).lower():
                raise ValueError(f"unexpected query marker for {seed}/{arm}/{split}/{gap}")
            if row.get("reset_backbone", "false") != str(reset_backbone).lower():
                raise ValueError(f"unexpected backbone reset for {seed}/{arm}/{split}/{gap}")
            if row.get("memory_only", "false") != str(memory_only and arm == "keyed").lower():
                raise ValueError(f"unexpected memory-only readout for {seed}/{arm}/{split}/{gap}")
            if row.get("train_rewrites", "false") != str(train_rewrites or mixed_training).lower():
                raise ValueError(f"unexpected rewrite training for {seed}/{arm}/{split}/{gap}")
            expected_rewrite_targets = 9_216 if mixed_training else 18_432 if train_rewrites else 0
            legacy_rewrite_targets = 18_432 if train_rewrites else 0
            if int(row.get("rewrite_targets", legacy_rewrite_targets)) != expected_rewrite_targets:
                raise ValueError(f"unexpected rewrite target budget for {seed}/{arm}/{split}/{gap}")
            if row.get("exact_write", "false") != str(exact_write and arm == "keyed").lower():
                raise ValueError(f"unexpected write rule for {seed}/{arm}/{split}/{gap}")
            delay = int(row.get("rewrite_gap", "0"))
            if delay not in delays:
                raise ValueError(f"unexpected delay after rewrite for {seed}/{arm}/{split}/{gap}")
            key = (seed, arm, split, gap, delay, write)
            if key not in expected:
                raise ValueError(f"duplicate or unexpected result {key}")
            expected.remove(key)
            updates, targets, cases = (int(row[k]) for k in ("updates", "train_targets", "cases"))
            if (updates, targets, cases) != (192, 18_432, 144):
                raise ValueError(f"unexpected training or evaluation budget for {key}")
            before, after, stale, preserved, exact = (int(row[k]) for k in (
                "before_exact", "after_exact", "stale", "preserved_exact", "all_exact",
            ))
            if not (0 <= exact <= min(before, after) <= max(before, after) <= cases
                    and 2 * exact <= preserved <= 2 * cases and 0 <= stale <= cases - after):
                raise ValueError(f"inconsistent update accuracy counts for {key}")
            if write == "same" and stale:
                raise ValueError(f"same-value control contains stale errors for {key}")
            if before_counts.setdefault(key[:4], before) != before:
                raise ValueError(f"first retrieval differs before the intervention for {key}")
            if reset_backbone and arm == "keyed":
                counts = (after, stale, preserved, exact)
                if reset_counts.setdefault((seed, split, gap, write), counts) != counts:
                    raise ValueError(f"keyed results depend on delay after backbone reset for {key}")
            if split == "test" and gap == 1024:
                label = write if rewrite_gaps is None else f"{write} delay={delay}"
                summary.setdefault((arm, label), []).append(exact)
    if expected:
        raise ValueError(f"missing {len(expected)} result rows")
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--binary", type=Path, help="run the experiment before auditing it")
    parser.add_argument("--study", choices=("query-orders", "session-update", "delayed-session-update", "retention-curve", "varied-retention", "marked-retention", "reset-backbone", "memory-only", "trained-rewrites", "mixed-training", "exact-write"), default="query-orders")
    args = parser.parse_args()
    def validate(source):
        if args.study == "query-orders":
            return audit(source)
        if args.study in ("retention-curve", "varied-retention", "marked-retention", "reset-backbone", "memory-only", "trained-rewrites", "mixed-training", "exact-write"):
            filler = "repeat" if args.study == "retention-curve" else "varied"
            return audit_session_update(source, rewrite_gaps=(0, 64, 256, 1024), filler=filler,
                                        query_marker=args.study in ("marked-retention", "reset-backbone", "memory-only", "trained-rewrites", "mixed-training", "exact-write"),
                                        reset_backbone=args.study == "reset-backbone",
                                        memory_only=args.study == "memory-only",
                                        train_rewrites=args.study == "trained-rewrites",
                                        mixed_training=args.study == "mixed-training",
                                        exact_write=args.study == "exact-write")
        return audit_session_update(source, rewrite_gap=256 if args.study == "delayed-session-update" else 0)

    if args.binary:
        with NamedTemporaryFile(dir=args.results.parent, suffix=".csv", delete=False) as pending:
            temporary = Path(pending.name)
            try:
                subprocess.run([args.binary.resolve(), f"--keyed-overwrite-{args.study}"],
                               stdout=pending, check=True)
                result = validate(temporary)
                temporary.replace(args.results)
            finally:
                temporary.unlink(missing_ok=True)
    else:
        result = validate(args.results)
    for (arm, order), counts in sorted(result.items()):
        print(f"{arm} {order}: {sum(counts)}/{144 * len(counts)} joint correct at 1024")


if __name__ == "__main__":
    main()
