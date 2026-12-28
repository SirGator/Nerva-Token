"""Small checks for unmasked probabilities and the held-out split."""
from math import log
import unittest

import direct_local_starts as check


class StartsTests(unittest.TestCase):
    @staticmethod
    def example():
        row = dict(seed="16370", shift="3", arm="starts/2/1",
                   single_events="0l--" * 8,
                   cold_logits="|".join([",".join(["0"]*21)]*72))
        score = dict.fromkeys(check.LOSSES, log(21))
        score.update(single=0, pair=0)
        return row, score

    def test_denominators_include_all_outputs(self):
        row, scores = self.example()
        check.probabilities(row, scores)
        self.assertAlmostEqual(scores["mass"], 4/21)
        self.assertAlmostEqual(scores["unseen"], 1/21**2)
        self.assertAlmostEqual(scores["full"], 4/21**3)

    def test_excluded_target_not_used_in_observed_training_loss(self):
        row, scores = self.example()
        codes = row["cold_logits"].split("|")
        # For noun 0, seed 16370 excludes modal 18. Its known verb would be 11.
        logits = ["0"] * 21
        logits[11] = "12"
        codes[5] = ",".join(logits)
        row["cold_logits"] = "|".join(codes)
        check.probabilities(row, scores)
        self.assertGreater(scores["unseen"], 1/21**2)
        codes[1] = codes[5]
        row["cold_logits"] = "|".join(codes)
        with self.assertRaises(AssertionError):
            check.probabilities(row, scores)

    def test_two_distinct_changes_require_four_branches(self):
        self.assertEqual(len(check.profiles("starts/2/2")), 4)
        self.assertEqual(len(check.profiles("starts/2/1")), 2)


if __name__ == "__main__":
    unittest.main()
