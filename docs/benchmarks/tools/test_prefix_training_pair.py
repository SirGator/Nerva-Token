"""Check orchestration order and publication of paired experiment reports."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prefix_training_pair import run


class PrefixTrainingPairTests(unittest.TestCase):
    def test_runs_both_arms_before_history_and_exports_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pair"
            with patch("prefix_training_pair.subprocess") as process:
                process.check_output.side_effect = [b"training\n", b"context\n"]
                run(Path("binary"), Path("corpus"), output,
                    ["37=first.nt", "91=second.nt"], "normalized-delta", 32, 1024, 64, 0.9995)
                commands = [call.args[0] for call in process.mock_calls]
                self.assertIn("--prefix-ablation=cold", commands[0])
                self.assertIn("--prefix-ablation=warm", commands[1])
                self.assertIn("--sample-prefix-tokens=1024", commands[0])
                self.assertIn("91-normalized-delta", commands[2])
                self.assertIn(f"seed37normalizeddelta={output}/cold/37-normalized-delta.nt", commands[3])
                self.assertIn(f"seed91normalizeddelta={output}/warm/91-normalized-delta.nt", commands[4])
                self.assertIn("--history", commands[5])
            self.assertEqual((output / "training.tsv").read_bytes(), b"training\n")
            self.assertEqual((output / "context.tsv").read_bytes(), b"context\n")
