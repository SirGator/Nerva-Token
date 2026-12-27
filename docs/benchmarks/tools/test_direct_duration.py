"""Regression cases for held-out schedule selection."""
from pathlib import Path
import tempfile
import unittest

from direct_duration import BASE, audit, confirm, search, select


class TestDuration(unittest.TestCase):
    def test_selects_only_complete_fine_tuning_from_three_validation_runs(self):
        def row(n, loss, phase="FineTuning", stage="validation"):
            return dict(updates=n, nll=loss, phase=phase, stage=stage)
        runs = {}
        for seed in range(3):
            runs[seed, "0.008", 256, 4096] = [
                row(512, 0), row(1024, 3.2), row(1536, 3.2), row(1024, 0, stage="test")]
            runs[seed, "0.004", 1024, 4096] = [
                row(2048, 0, phase="Consolidation"), row(3072, 3.2)]
        self.assertEqual(select(runs), BASE)
        runs[0, "0.004", 1024, 4096][-1]["nll"] = 3.1
        self.assertEqual(select(runs), ("0.004", 1024, 3072))
        del runs[1, "0.004", 1024, 4096]
        with self.assertRaisesRegex(ValueError, "three validation"):
            select(runs)

    def test_disjoint_confirmation_and_missing_results(self):
        self.assertEqual(len(set(search())), 24)
        self.assertEqual(len(confirm(BASE)), 3)
        validation = {s for s, *_ in search()}
        confirmation = {s for s, *_ in confirm(("0.012", 1024, 3072))}
        self.assertFalse(validation & confirmation)
        with tempfile.TemporaryDirectory() as d:
            incomplete = Path(d) / "incomplete.tsv"
            incomplete.write_text("run\n")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                audit(incomplete, search(), False)


if __name__ == "__main__":
    unittest.main()
