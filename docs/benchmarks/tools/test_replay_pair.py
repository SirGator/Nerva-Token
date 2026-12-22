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


if __name__ == "__main__":
    unittest.main()
