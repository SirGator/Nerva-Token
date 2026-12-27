"""Regression and negative checks for the cross-archive comparison."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from h97_pair_order import audit


class PairOrder(unittest.TestCase):
    archive = Path(__file__).resolve().parents[1] / "h97-pair-order.tsv"

    def test_archive(self):
        self.assertEqual(len(audit(self.archive)), 72)

    def test_invalid_budget_initial_state_and_reference(self):
        rows = self.archive.read_text().splitlines()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.tsv"
            for arm, update, field, value, error in [
                ("Paired", 1024, 4, "90111", "inconsistent"),
                ("Split", 0, 12, "0.5", "initial"),
                ("Shuffle", 1024, 6, "0.5", "H95 mismatch"),
            ]:
                with self.subTest(arm=arm):
                    changed = rows.copy()
                    index = next(i for i, row in enumerate(rows)
                                 if row.startswith(f"13501\t{arm}\ttest\t{update}\t"))
                    fields = rows[index].split("\t")
                    fields[field] = value
                    changed[index] = "\t".join(fields)
                    path.write_text("\n".join(changed))
                    with self.assertRaisesRegex(ValueError, error):
                        audit(path)


if __name__ == "__main__":
    unittest.main()
