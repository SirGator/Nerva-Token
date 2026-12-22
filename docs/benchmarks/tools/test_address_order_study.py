"""Check that the recall study rejects incomplete runs and changed budgets."""

from itertools import product
import unittest

from address_order_study import SPLITS, audit


class AddressOrderStudyTests(unittest.TestCase):
    def test_requires_all_held_out_orders_and_fixed_training_budget(self):
        rows = {(seed, arm, split, delay): {
            "updates": "864", "train_targets": "20736",
            "targets": "960" if split == "test-held-out-orders" else "192" if split == "validation" else "240",
        } for seed, arm, (split, delay) in product(
            ("11", "37", "91"), ("identity", "shared", "separate"), SPLITS)}
        self.assertIs(audit(rows), rows)
        key = ("91", "separate", "test-held-out-orders", "64")
        row = rows.pop(key)
        with self.assertRaisesRegex(ValueError, "unexpected address study conditions"):
            audit(rows)
        rows[key] = {**row, "targets": "240"}
        with self.assertRaisesRegex(ValueError, "unexpected training or evaluation budget"):
            audit(rows)
