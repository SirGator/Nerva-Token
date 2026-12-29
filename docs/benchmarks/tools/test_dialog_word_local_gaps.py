import unittest
from collections import Counter

import dialog_word_local_gaps as x


class LocalGapsTest(unittest.TestCase):
    def test_mask_is_a_training_clock_not_an_input_code(self):
        ref, opt, code, ids = x.j.tail.prepare(16530, "finish")
        x.validate(ref, code)
        for k in ("g3-late", "g035-all", "g345-late", "g12-all"):
            seq, args, ports, indices = x.prepare(16530, k)
            self.assertEqual((seq, ports.vocab, indices), (ref, code.vocab, ids))
            self.assertEqual(
                args, opt + ["--input-pauses", "choose", x.ARMS[k][0], str(x.ARMS[k][1])]
            )
        for kind, budget in (("random", 1), ("even", 8)):
            seq, opts, _, _ = x.j.prepare(16530, f"{kind}-{budget}-late")
            self.assertEqual(Counter(seq), Counter(ref))
            self.assertEqual(opts, opt + ["--input-pauses", kind, str(budget), "1909"])

    def test_all_blocks_have_known_tick_budgets(self):
        for positions, start in x.ARMS.values():
            tokens = list(map(int, positions.split(",")))
            steps = x.m.HALF * 2 + 1 - start
            self.assertTrue(all(0 <= i <= 5 for i in tokens))
            self.assertEqual(steps % len(tokens), 0)
            self.assertIn(steps, (1908, 3816))
        with self.assertRaises(ValueError):
            x.validate([], None)
