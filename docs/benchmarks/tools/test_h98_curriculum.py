"""Check the frozen comparisons and invalid measurements in the H98 pilot."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from h98_curriculum import audit


class Curriculum(unittest.TestCase):
    archive = Path(__file__).resolve().parents[1] / "h98-curriculum.tsv"

    def test_archive(self):
        self.assertEqual(len(audit(self.archive)), 72)

    def test_invalid_budget_initial_state_reference_and_loss(self):
        rows = self.archive.read_text().splitlines()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.tsv"
            for arm, update, field, value, error in [
                ("Early", 1024, 4, "90111", "inconsistent"),
                ("Late", 0, 7, "0.5", "initial"),
                ("Constant", 1024, 6, "0.5", "H95 mismatch"),
                ("Late", 1024, 7, "700.0", "inconsistent"),
                ("Early", 1024, 13, "33", "inconsistent"),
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
