import unittest

import dialog_word_serial_confirm as c


class ReplicationTest(unittest.TestCase):
    def test_primary_uses_all_lengths_and_independent_starts(self):
        held = [5] * 14 + [6] * 6
        user = [7] * 20
        seen = [114, 570, 1140]
        self.assertTrue(c.passes(user, held, seen, 116))
        self.assertFalse(c.passes(user, held, seen, 117))
        for index in range(3):
            missing = seen.copy()
            missing[index] -= 1
            self.assertFalse(c.passes(user, held, missing, 116))
        self.assertFalse(c.passes(user, [4] * 13 + [7] * 7, seen, 116))
        self.assertTrue(c.passes(user, [5] * 10 + [6] * 10, seen, 116))
        self.assertFalse(c.passes(user, [5] * 9 + [6] * 11, seen, 116))
        self.assertFalse(c.passes([10] * 13 + [6] * 7, held, seen, 116))

    def test_probe_patterns_separate_repetition_from_unseen_output_and_length(self):
        self.assertEqual(c.shape("FFE?", "FE.BF"), "AB.")
        self.assertEqual(c.shape("EEF?", "EE.FF"), "AA.")
        self.assertEqual(c.shape("FEBC?", "FFCC."), "AADD.")
        self.assertEqual(c.shape("BBF?", "EBFBF"), "xABAB!")
        self.assertEqual(c.shape("BBF?", ".BFBF"), ".")

    def test_controlled_exposure(self):
        self.assertFalse(set(c.SEEDS).intersection(c.t.s.SEEDS))
        seed = c.SEEDS.start
        expected = c.t.program(seed, "mixed-held")[1]
        for arm in c.ARMS:
            self.assertEqual(c.t.program(seed, arm)[1], expected)
        with self.assertRaises(ValueError):
            c.verify({"version": 1, "runs": []})
        self.assertEqual(c.contrast([3, 5, 4, 0], [1, 1, 4, 1]), (5, 2, 1, 1))


if __name__ == "__main__":
    unittest.main()
