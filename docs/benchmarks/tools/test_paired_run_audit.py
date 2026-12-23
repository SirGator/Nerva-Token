import tempfile
import unittest
from pathlib import Path

from paired_run_audit import audit, read_log, training_time_caps


class PairedRunAuditTests(unittest.TestCase):
    def test_matches_the_latest_validated_reference_under_each_cap(self):
        points = [
            {"paired_update_budget": update, "nerva_milliseconds": nerva, "transformer_milliseconds": reference,
             "nerva_predictions": update * 8, "transformer_predictions": update * 8}
            for update, nerva, reference in [(1, 4, 5), (2, 20, 10), (3, 32, 12), (4, 45, 18)]
        ]
        scores = [{"update": update, "nerva": 2.0, "transformer": 1.5} for update in (1, 2, 3)]
        matches = training_time_caps(points, scores)
        self.assertEqual([(row["nerva"]["update"], row["transformer"]["update"]) for row in matches],
                         [(2, 3), (3, 3)])
        self.assertEqual(matches[0]["transformer"]["predictions"], 24)

    def test_requires_equal_budgets_finite_losses_and_complete_exports(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            log = run / "trial.log"
            reference = run / "transformer.nt"
            text = (
                "update=4 train_loss=1.5\n"
                "paired_update_budget=4 nerva_start=0 transformer_start=0 "
                "nerva_predictions=32 transformer_predictions=32 "
                "nerva_milliseconds=40 transformer_milliseconds=30\n"
                "validation_after=1.5\ntest_after=1.6\n"
                "transformer_validation_after=1.4\ntransformer_test_after=1.5\n"
            )
            log.write_text(text + "update=8")
            self.assertEqual(read_log(log)["updates"], [4])
            with self.assertRaisesRegex(ValueError, "terminal archives"):
                audit(log, run, reference, 4)
            for path in (run / "model.nt", run / "training.nt", reference):
                path.write_bytes(b"archive")
            report = audit(log, run, reference, 4)
            self.assertEqual(report["status"], "verified")
            self.assertEqual(report["predictions_per_update"], 8)
            self.assertEqual(report["paired_training_predictions_per_model"], 32)
            self.assertEqual(report["training_throughput"][0]["nerva_tokens_per_second"], 800)
            valid_earlier = ("paired_update_budget=2 nerva_start=0 transformer_start=0 "
                             "nerva_predictions=16 transformer_predictions=16 "
                             "nerva_milliseconds=10 transformer_milliseconds=15\n")
            log.write_text(valid_earlier + text)
            intervals = audit(log, run, reference, 4)["training_throughput"]
            self.assertAlmostEqual(intervals[1]["nerva_tokens_per_second"], 16000 / 30)
            log.write_text(valid_earlier.replace("nerva_milliseconds=10", "nerva_milliseconds=50") + text)
            with self.assertRaisesRegex(ValueError, "training time decreased"):
                audit(log, run, reference, 4)
            earlier = ("paired_update_budget=2 nerva_start=0 transformer_start=0 "
                       "nerva_predictions=12 transformer_predictions=12\n")
            log.write_text(earlier + text)
            with self.assertRaisesRegex(ValueError, "predictions per update"):
                audit(log, run, reference, 4)
            log.write_text(text.replace("predictions=32", "predictions=0"))
            with self.assertRaisesRegex(ValueError, "predictions per update"):
                audit(log, run, reference, 4)
            log.write_text(text.replace("transformer_predictions=32", "transformer_predictions=24"))
            with self.assertRaisesRegex(ValueError, "training budgets differ"):
                audit(log, run, reference, 4)
            log.write_text(text.replace("nerva_start=0", "nerva_start=1"))
            with self.assertRaisesRegex(ValueError, "training budgets differ"):
                audit(log, run, reference, 4)
            log.write_text(text.replace("test_after=1.6", "test_after=NaN"))
            with self.assertRaisesRegex(ValueError, "invalid or missing test_after"):
                audit(log, run, reference, 4)


if __name__ == "__main__":
    unittest.main()
