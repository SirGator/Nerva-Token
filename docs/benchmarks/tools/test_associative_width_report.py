"""Regression checks for holding training inputs fixed across key widths."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from associative_width_report import compare


class AssociativeWidthReportTests(unittest.TestCase):
    def test_rejects_different_checkpoint_and_checks_matrix_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            baseline, candidate = [Path(temporary) / name for name in ("baseline", "candidate")]
            label = "17-normalized-delta"
            for directory, block, keys in ((baseline, 16, 151), (candidate, 64, 38)):
                directory.mkdir()
                stem = directory / label
                command = ["binary", "--fit-associative", "training.nt", str(stem), "32",
                           "0.15", f"--key-block={block}"]
                stem.with_suffix(".command.json").write_text(json.dumps(command))
                stem.with_suffix(".log").write_text(
                    f"associative_rule=normalized-delta key_block={block} key_width={keys} value_width=2413\n"
                    f"associative_matrix_bytes_per_session={keys * 2413 * 4}\n"
                    "update=32 train_loss=6.0\ntrain_seconds=4.0\n")
            score = {("validation", "pg514.txt"): (256, 1, 5.0, 0.95)}
            with patch("associative_width_report.score_rows", return_value=score):
                rows = list(compare(baseline, candidate, [label]))
                self.assertEqual(rows[0][4:8], (16, 64, 1457452, 366776))
                self.assertEqual(rows[0][10:12], ("0.950000000", "0.950000000"))
                command[2] = "different-training.nt"
                stem.with_suffix(".command.json").write_text(json.dumps(command))
                with self.assertRaisesRegex(ValueError, "must change only the key block"):
                    list(compare(baseline, candidate, [label]))


if __name__ == "__main__":
    unittest.main()
