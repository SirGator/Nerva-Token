import json
import unittest

from prose_paired_greedy import SAMPLE_SETTINGS, paired_rows, phrase_support, sampled_rows


class PairedGreedyReport(unittest.TestCase):
    def test_phrase_support_counts_continuations_instead_of_occurrences(self):
        phrase = ("yes", "i", "said", "leaving", "the")
        repeated = "Yes, I said, leaving the. " * 4
        rows = [repeated, "Then yes I said leaving the hall.", "Only four words here."]
        support = phrase_support(rows)
        self.assertEqual(support[0], (phrase, 2))
        self.assertEqual(dict(support)[("i", "said", "leaving", "the", "yes")], 1)
        self.assertEqual(phrase_support(["only four words here"]), [])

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

    def test_multiple_sample_logs_require_distinct_seeds_and_matched_settings(self):
        def log(seed, temperature="0.8"):
            return f"comparison_sample_seed={seed} temperature={temperature} top_p=1\n{self.record}"

        rows = sampled_rows([log(73), log(149)], self.prompts, set())
        self.assertEqual([(row[0], row[len(SAMPLE_SETTINGS)]) for row in rows],
                         [(73, "nerva"), (73, "transformer"),
                          (149, "nerva"), (149, "transformer")])
        with self.assertRaisesRegex(ValueError, "duplicate comparison sample seed"):
            sampled_rows([log(73), log(73)], self.prompts, set())
        with self.assertRaisesRegex(ValueError, "settings differ"):
            sampled_rows([log(73), log(149, "0.9")], self.prompts, set())
        penalized = log(149).replace("top_p=1", "top_p=1 repetition_penalty=1.2 repetition_window=24")
        with self.assertRaisesRegex(ValueError, "settings differ"):
            sampled_rows([log(73), penalized], self.prompts, set())
        penalized_rows = sampled_rows([penalized], self.prompts, set())
        self.assertEqual(penalized_rows[0][3:5], ("1.2", "24"))
