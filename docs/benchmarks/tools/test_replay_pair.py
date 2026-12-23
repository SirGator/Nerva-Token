import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from replay_pair import equivalent_runs, measure, parse_phases, update_losses, validation_loss


class ReplayPairTests(unittest.TestCase):
    def test_validation_requires_the_full_archive_budget_and_finite_loss(self):
        log = "budget\ttargets\tloss\narchive\t32\t2.25\n"
        self.assertEqual(validation_loss(log, 32), 2.25)
        with self.assertRaisesRegex(ValueError, "target count"):
            validation_loss(log, 64)
        with self.assertRaisesRegex(ValueError, "invalid validation loss"):
            validation_loss(log.replace("2.25", "nan"), 32)

    def test_equivalence_checks_reported_steps_but_allows_different_segment_payloads(self):
        baseline = {"loss": 1.5, "replay_recorded_steps": 1024, "peak_replay_edge_field_bytes": 100}
        self.assertTrue(equivalent_runs(baseline, {**baseline, "peak_replay_edge_field_bytes": 200}))
        self.assertFalse(equivalent_runs(baseline, {**baseline, "replay_recorded_steps": 1023}))
        self.assertTrue(equivalent_runs(baseline, {"loss": 1.5}))

    def test_measure_validates_budget_and_fingerprints_archives(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "baseline"
            command = [sys.executable, "-c", """
from pathlib import Path
import sys
output = Path(sys.argv[1])
output.mkdir()
for name in ("model.nt", "training.nt"):
    (output / name).write_bytes(name.encode())
print("targets\tloss\tseconds")
print("512\t1.5\t0.5")
print("replay_recorded_steps=1024 peak_replay_edge_field_bytes=111186432", file=sys.stderr)
""", str(output)]
            result = measure(command, output, 512)
            self.assertEqual(result["loss"], 1.5)
            self.assertEqual(result["replay_recorded_steps"], 1024)
            self.assertEqual(result["peak_replay_edge_field_bytes"], 111186432)
            if sys.platform.startswith("linux"):
                self.assertGreater(result["peak_host_rss_bytes"], 0)
            self.assertNotEqual(result["artifacts"]["model.nt"], result["artifacts"]["training.nt"])
            wrong_output = output.with_name("wrong")
            command[-1] = str(wrong_output)
            with self.assertRaisesRegex(ValueError, "target budget"):
                measure(command, wrong_output, 256)

    def test_records_failed_arm_and_round(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_file = root / "input"
            input_file.write_text("test data")
            binary = root / "fail"
            binary.write_text("#!/bin/sh\nexit 7\n")
            binary.chmod(0o755)
            output = root / "output"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("replay_pair.py")),
                 str(binary), str(binary), str(input_file), str(input_file), str(output), "0"],
                capture_output=True, check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["failed_round"], 1)
            self.assertEqual(report["failed_arm"], "baseline")


    def test_reads_nested_phases_and_accepts_older_binaries(self):
        log = ("preparation=0.1 accumulation=1.5 gradient_preparation=0.1 optimizer=0.2\n"
               "initial_forward=0.2 replay_forward=0.4 replay_backward=0.6\n")
        self.assertEqual(parse_phases(log, 2.0)["replay_backward"], 0.6)
        self.assertEqual(parse_phases("older binary: no timings", 2.0), {})
        with self.assertRaisesRegex(ValueError, "exceed"):
            parse_phases(log.replace("replay_backward=0.6", "replay_backward=1.0"), 2.0)
        with self.assertRaisesRegex(ValueError, "exceed"):
            parse_phases(log, 1.0)


    def test_requires_matching_update_records(self):
        log = "replay_update=1 targets=512 loss=6.0\nreplay_update=2 targets=512 loss=5.9\n"
        self.assertEqual(update_losses(log, 2, 512), [6.0, 5.9])
        with self.assertRaisesRegex(ValueError, "invalid replay update"):
            update_losses(log, 2, 256)
        with self.assertRaisesRegex(ValueError, "incomplete replay update"):
            update_losses("", 2, 512)


if __name__ == "__main__":
    unittest.main()
