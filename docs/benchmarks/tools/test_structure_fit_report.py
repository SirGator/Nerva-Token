"""Regression checks for isolating readout work from training budgets."""

import unittest

from structure_fit_report import SPLITS, summarize


def run(edges, loss, targets=3072):
    return {doc: {"updates": "32", "train_targets": str(targets), "split": split,
                  "targets": "256", "steps": "512", "aggregated_edges": str(edges),
                  "loss": str(loss), "training_edge_slots": str(edges * 12), "training_seconds": "4.0"}
            for doc, split in SPLITS.items()}


class StructureFitReportTests(unittest.TestCase):
    def test_summarizes_matching_inference_and_training_budgets(self):
        rows = list(summarize({("seed37", 0): run(100, 5)}, {("seed37", 16): run(50, 5.2)}))
        self.assertEqual(rows[1][:10],
                         ("seed37", 16, "test", "5.000000", "5.200000", "+0.200000", 200, 100, "1200", "600"))

    def test_rejects_mismatched_training_budget(self):
        with self.assertRaisesRegex(ValueError, "mismatched training or evaluation budget"):
            list(summarize({("seed37", 0): run(100, 5)}, {("seed37", 16): run(50, 5.2, 6144)}))

    def test_rejects_no_inference_work_reduction(self):
        with self.assertRaisesRegex(ValueError, "did not reduce inference work"):
            list(summarize({("seed37", 0): run(100, 5)}, {("seed37", 16): run(100, 5.2)}))


if __name__ == "__main__":
    unittest.main()
