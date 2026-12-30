import unittest

import dialog_word_rule_cells as cells


class SingleTransfers(unittest.TestCase):
    def test_requires_both_directions_at_exact_ids(self):
        base = (0, 0, 1, 1) * 4
        votes = (0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0)
        c = cells.score_rows(votes, base, [22, 24, 27, 83])
        self.assertEqual((c["whole"], c["any"], c["multiple"]), (1, 1, 1))
        self.assertEqual((c[22], c[24], c[27], c[83]), (1, 0, 0, 1))
        for bad in (
            votes[:-1],
            (0, 0) + votes[2:],
            votes[:3] + (1,) + votes[4:],
            votes[:-1] + (11,),
        ):
            with self.assertRaises(ValueError):
                cells.score_rows(bad, base, [22, 24, 27, 83])

    def test_whole_can_flip_without_single_change(self):
        c = cells.score_rows((0, 1, 1, 0, 0, 1, 0, 1), (0, 0, 1, 1) * 4, [28, 25])
        self.assertEqual((c["whole"], c["any"], c["multiple"]), (1, 0, 0))
