from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from prose_context_swaps import evaluate_archive


class ContextSwapTests(unittest.TestCase):
    def test_requires_finite_balanced_prefix_and_target_grid(self):
        path = Path("pg55.txt")
        rows = [
            "document\ttarget_cut\tother_cut\tprefix_tokens\tmatched_tail\ttarget_tokens\ttrue_loss\tswapped_loss"
        ]
        rows.extend(
            f'"pg55.txt"\t{left}\t{right}\t{prefix}\t2\t{target}\t2.0\t2.1'
            for (left, right), prefix, target in product(((48, 144), (144, 48)), (24, 48), (4, 16))
        )
        with patch("prose_context_swaps.subprocess.check_output", return_value="\n".join(rows)):
            self.assertEqual(len(evaluate_archive("binary", [path], "archive.nt", ("--archived-readout",))), 8)
        with patch("prose_context_swaps.subprocess.check_output", return_value="\n".join(rows[:-1])):
            with self.assertRaisesRegex(ValueError, "unbalanced"):
                evaluate_archive("binary", [path], "archive.nt", ())
        raw = "\n".join(rows).replace("\t2.1", "\tnan")
        with patch("prose_context_swaps.subprocess.check_output", return_value=raw):
            with self.assertRaisesRegex(ValueError, "invalid swap losses"):
                evaluate_archive("binary", [path], "archive.nt", ())


if __name__ == "__main__":
    unittest.main()
