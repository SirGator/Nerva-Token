import json
import unittest

from prose_paired_greedy import paired_rows


class PairedGreedyReport(unittest.TestCase):
    def setUp(self):
        self.prompt = " 'yes', she said. "
        self.prompts = {("55", 42, 48): (self.prompt, "have")}
        self.nerva = "have a word. " * 9
        self.transformer = "room to walk. " * 6
        self.record = (
            f"comparison_prompt=1 prompt={json.dumps(self.prompt)} "
            f"nerva={json.dumps(self.nerva)} transformer={json.dumps(self.transformer)}"
        )

    def test_both_continuations_are_scored_and_preserved(self):
        left, right = paired_rows(self.record, self.prompts, {"have", "room"})
        self.assertEqual((left[0], left[5], left[6], left[8]), ("nerva", "have", 1, 61))
        self.assertEqual((right[0], right[5], right[6], right[8]), ("transformer", "room", 0, 61))
        self.assertEqual((left[-1], right[-1]), (repr(self.nerva), repr(self.transformer)))

    def test_incomplete_duplicate_and_mismatched_comparisons_are_rejected(self):
        for log in ("", self.record + "\n" + self.record,
                    self.record.replace("she said", "he said"),
                    self.record.replace("comparison_prompt=1", "comparison_prompt=2")):
            with self.subTest(log=log), self.assertRaises(ValueError):
                paired_rows(log, self.prompts, set())
