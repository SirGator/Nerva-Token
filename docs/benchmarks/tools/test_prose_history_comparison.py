import tempfile
import unittest
from pathlib import Path

from prose_history_comparison import compare, load_windows


class HistoryComparisonTest(unittest.TestCase):
    def test_exact_alignment_and_weighted_losses(self):
        slow = {("book", 1, 2, 16): 3.0, ("book", 1, 2, 2048): 2.0,
                ("book", 10, 4, 16): 1.0, ("book", 10, 4, 2048): 1.5}
        report = compare({"slow": slow, "control": dict(slow)}, 16, 2048)["slow"]["book"]
        self.assertEqual(report["predictions"], 6)
        self.assertEqual(report["delta"], 0)
        self.assertEqual(report["loss_by_history"], {16: 5 / 3, 2048: 5 / 3})
        self.assertEqual((report["improved"], report["unchanged"], report["worsened"]), (1, 0, 1))
        with self.assertRaisesRegex(ValueError, "target positions"):
            compare({"slow": slow, "control": {k: v for k, v in slow.items() if k[1] == 1}}, 16, 2048)
        del slow[("book", 10, 4, 2048)]
        with self.assertRaisesRegex(ValueError, "missing a history"):
            compare({"slow": slow}, 16, 2048)

    def test_duplicate_window_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.tsv"
            line = "book\t1\t8\t16\t5.0\n"
            path.write_text(
                "document\tfirst_target_token_index\tpredicted_tokens\thistory_tokens\tnats_per_token\n"
                + line + line
            )
            with self.assertRaisesRegex(ValueError, "duplicate window"):
                load_windows(path)


if __name__ == "__main__":
    unittest.main()
