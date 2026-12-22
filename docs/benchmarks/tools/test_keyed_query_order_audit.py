import csv
from itertools import product
from pathlib import Path
import tempfile
import unittest

from keyed_query_order_audit import ARMS, ORDERS, SEEDS, SPLITS, audit, audit_session_update


class QueryOrderAuditTests(unittest.TestCase):
    def test_requires_the_complete_grid_with_consistent_joint_counts(self):
        with tempfile.TemporaryDirectory() as work:
            results = Path(work) / "results.csv"
            with results.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("seed", "arm", "updates", "train_targets", "split", "gap", "relative_order",
                                 "cases", "session_joint_exact", "session_replaced_correct", "session_preserved_correct"))
                for seed, arm, (split, gap), order in product(SEEDS, ARMS, SPLITS, ORDERS):
                    writer.writerow((seed, arm, 192, 18_432, split, gap, order, 144, 10, 20, 30))
            self.assertEqual(audit(results)["keyed", "012"], [10, 10, 10])
            lines = results.read_text().splitlines(keepends=True)
            results.write_text("".join(lines[:-1]))
            with self.assertRaisesRegex(ValueError, "missing 1 result"):
                audit(results)
            results.write_text("".join(lines + [lines[-1]]))
            with self.assertRaisesRegex(ValueError, "duplicate or unexpected result"):
                audit(results)
            results.write_text("".join(lines[:-1] + [lines[-1].replace(",10,20,30", ",30,20,30")]))
            with self.assertRaisesRegex(ValueError, "inconsistent accuracy"):
                audit(results)

    def test_session_update_pairs_have_identical_before_write_accuracy(self):
        with tempfile.TemporaryDirectory() as work:
            results = Path(work) / "results.csv"
            with results.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("seed", "arm", "updates", "train_targets", "split", "gap", "rewrite_gap", "write",
                                 "cases", "before_exact", "after_exact", "stale", "preserved_exact", "all_exact"))
                for seed, arm, (split, gap), write in product(SEEDS, ARMS, SPLITS, ("same", "changed")):
                    writer.writerow((seed, arm, 192, 18_432, split, gap, 256, write,
                                     144, 30, 20, int(write == "changed"), 30, 10))
            self.assertEqual(audit_session_update(results, rewrite_gap=256)["keyed", "changed"], [10, 10, 10])
            with self.assertRaisesRegex(ValueError, "unexpected delay after rewrite"):
                audit_session_update(results)
            lines = results.read_text().splitlines(keepends=True)
            delays = (0, 64, 256, 1024)
            combined = [lines[0]] + [
                line.replace(",256,", f",{delay},") for delay in delays for line in lines[1:]
            ]
            results.write_text("".join(combined))
            curve = audit_session_update(results, rewrite_gaps=delays)
            self.assertEqual(curve["keyed", "changed delay=1024"], [10, 10, 10])
            with self.assertRaisesRegex(ValueError, "unexpected filler"):
                audit_session_update(results, rewrite_gaps=delays, filler="varied")
            with self.assertRaisesRegex(ValueError, "unexpected query marker"):
                audit_session_update(results, rewrite_gaps=delays, query_marker=True)
            with self.assertRaisesRegex(ValueError, "unexpected backbone reset"):
                audit_session_update(results, rewrite_gaps=delays, reset_backbone=True)
            with self.assertRaisesRegex(ValueError, "unexpected memory-only readout"):
                audit_session_update(results, rewrite_gaps=delays, memory_only=True)
            with self.assertRaisesRegex(ValueError, "unexpected rewrite training"):
                audit_session_update(results, rewrite_gaps=delays, train_rewrites=True)
            with self.assertRaisesRegex(ValueError, "unexpected write rule"):
                audit_session_update(results, rewrite_gaps=delays, exact_write=True)
            mixed = [combined[0].rstrip() + ",train_rewrites,rewrite_targets\n"] + [
                line.rstrip() + ",true,9216\n" for line in combined[1:]
            ]
            results.write_text("".join(mixed))
            self.assertEqual(audit_session_update(results, rewrite_gaps=delays, mixed_training=True),
                             curve)
            mixed[-1] = mixed[-1].replace(",9216", ",9217")
            results.write_text("".join(mixed))
            with self.assertRaisesRegex(ValueError, "unexpected rewrite target budget"):
                audit_session_update(results, rewrite_gaps=delays, mixed_training=True)
            results.write_text("".join(combined[:-1]))
            with self.assertRaisesRegex(ValueError, "missing 1 result"):
                audit_session_update(results, rewrite_gaps=delays)
            lines[-1] = lines[-1].replace(",144,30,", ",144,31,")
            results.write_text("".join(lines))
            with self.assertRaisesRegex(ValueError, "first retrieval differs"):
                audit_session_update(results, rewrite_gap=256)


if __name__ == "__main__":
    unittest.main()
