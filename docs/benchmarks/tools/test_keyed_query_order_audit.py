import csv
from itertools import product
from pathlib import Path
import tempfile
import unittest

from keyed_query_order_audit import ARMS, ORDERS, SEEDS, SPLITS, audit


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


if __name__ == "__main__":
    unittest.main()
