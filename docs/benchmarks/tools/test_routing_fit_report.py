"""Regression checks for matching static and dynamic experiment budgets."""

from pathlib import Path
import tempfile
import unittest

from routing_fit_report import load, summarize


BENCHMARKS = Path(__file__).resolve().parents[1]


class RoutingFitReportTests(unittest.TestCase):
    def setUp(self):
        self.static_path = BENCHMARKS / "medium-static-routing-fit.tsv"
        self.static = load(self.static_path, "topology", "loss_after", {"amplitude", "usage"})
        self.dynamic = load(BENCHMARKS / "medium-routing-budget-fit.tsv", "training", "loss",
                            {"archive", "budget4"})

    def test_matched_runs_report_archive_budget_and_sparse_work(self):
        rows = list(summarize(self.static, self.dynamic))
        self.assertEqual(len(rows), 16)
        self.assertIn(("seed37", "test", "usage", 2, 512, "5.821864", 9871360), rows)
        self.assertIn(("seed37", "test", "archive", 2, 512, "5.507426", 59228160), rows)

    def test_comparison_rejects_mismatched_training_budget(self):
        documents = self.static["seed37", "test"]["usage"]
        budget, loss, edges = documents["pg55.txt"]
        documents["pg55.txt"] = (128, 12288, *budget[2:]), loss, edges
        with self.assertRaisesRegex(ValueError, "mismatched documents or budgets"):
            list(summarize(self.static, self.dynamic))

    def test_loader_rejects_truncated_run(self):
        rows = self.static_path.read_text().splitlines()
        with tempfile.TemporaryDirectory() as temporary:
            partial = Path(temporary) / "summary.tsv"
            partial.write_text("\n".join(rows[:-1]) + "\n")
            with self.assertRaisesRegex(ValueError, "incomplete measurements"):
                load(partial, "topology", "loss_after", {"amplitude", "usage"})


if __name__ == "__main__":
    unittest.main()
