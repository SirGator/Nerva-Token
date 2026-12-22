import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from replay_pair import measure


class ReplayPairTests(unittest.TestCase):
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
""", str(output)]
            result = measure(command, output, 512)
            self.assertEqual(result["loss"], 1.5)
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


if __name__ == "__main__":
    unittest.main()
