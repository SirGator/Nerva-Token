"""Check that the recall study rejects incomplete runs and changed budgets."""

from itertools import product
import unittest

from address_order_study import SPLITS, audit, geometry_rows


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

    def test_requires_geometry_pairs_for_nonzero_keys(self):
        key = ("91", "separate", "test-held-out-orders", "64")
        row = {"targets": "8", "mean_abs_key_cosine": "0.5", "key_pairs": "12",
               "mean_key_cosine_distance": "0.25", "matched_keys": "8", "zero_keys": "0"}
        self.assertEqual(list(geometry_rows({"delta": {key: row}}))[0][-5:],
                         ("0.5", 12, "0.25", 8, 0))
        row["key_pairs"] = "11"
        with self.assertRaisesRegex(ValueError, "missing key pairs"):
            list(geometry_rows({"delta": {key: row}}))
