"""Regression cases for the predeclared selection rule."""
from pathlib import Path
import tempfile
import unittest

from direct_data import audit, choose, volumes


def example(pairs, valid, nll):
    return {"data": "stories", "pairs": str(pairs), "valid_pairs": valid, "nll": str(nll)}


class TestChoice(unittest.TestCase):
    def winner(self, *stories):
        rows = [*stories, {"data": "books", "nll": "4.1"}, {"data": "books", "nll": "4.0"}]
        selected = choose(rows)
        self.assertIs(selected["books"], rows[-1])
        return selected["stories"]

    def test_require_minimum_then_compare_free_pairs_then_loss(self):
        below = example(27, 32, 0.6)
        top = example(28, 29, 0.8)
        self.assertIs(self.winner(below, example(32, 28, 0.7), example(32, 29, 0.9), top), top)

    def test_fallback_leads_with_context(self):
        top = example(27, 12, 0.9)
        self.assertIs(self.winner(example(26, 31, 0.7), example(27, 11, 0.8), top), top)

    def test_incomplete_arms_rejected(self):
        self.assertEqual(len(set(volumes())), 48)
        with tempfile.TemporaryDirectory() as directory:
            incomplete = Path(directory) / "incomplete.tsv"
            incomplete.write_text("run\n")
            with self.assertRaisesRegex(ValueError, "incomplete grid"):
                audit(incomplete, incomplete, volumes(), "validation")


if __name__ == "__main__":
    unittest.main()
