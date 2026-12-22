import tempfile
import unittest
from pathlib import Path

from paired_run_audit import audit, read_log


class PairedRunAuditTests(unittest.TestCase):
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
            self.assertEqual(audit(log, run, reference, 4)["status"], "verified")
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
