import unittest

import dialog_assistant_length as h


class LengthTest(unittest.TestCase):
    def test_delays_are_per_question_and_do_not_supply_answers(self):
        items = {label: list(h.b.t.cases("order", label))[:4] for label in ("pair", "phrase")}
        rows = {
            "pair": [{"prompt_tokens": 10}] * 4,
            "phrase": [{"prompt_tokens": n} for n in (25, 25, 20, 20)],
        }
        delta = h.gaps(items, rows)
        self.assertEqual(delta, {10: [2, 3], 15: [0, 1]})
        for i in range(4):
            q = items["pair"][i]
            self.assertEqual(
                h.request(items["pair"], delta).count(q.prompt.encode().hex() + "\n"), len(h.TRIALS)
            )
        rows["phrase"][0] = {"prompt_tokens": 10}
        self.assertRaises(ValueError, h.gaps, items, rows)

    def test_reset_erases_prefix_not_the_question(self):
        h.check_header("12\t0\t5", "reset", 12, 5)
        h.check_header("12\t24\t5", "silent", 12, 5)
        self.assertRaises(ValueError, h.check_header, "12\t12\t5", "silent", 12, 5)
        self.assertRaises(ValueError, h.check_header, "12\t24\t5", "reset", 12, 5)

    def test_repeated_ports_skip_control_symbols(self):
        self.assertFalse(h.repeated([7, 7, 7, 6, 7, 7, 7, 1]))
        self.assertTrue(h.repeated([6, 7, 7, 7, 7, 1]))
        self.assertFalse(h.repeated([0, 0, 0, 0]))

    def test_correct_cases_have_to_fail_together(self):
        before = [True] * 374 + [False] * 394
        after = [False] * 280 + [True] * 141 + [False] * 347
        r = h.compare(before, after, after)
        self.assertTrue(h.criterion(r))
        self.assertEqual((r["lost_also"], r["survived"], r["gained"]), (280, 94, 47))
        for k, n in (("lost_also", 209), ("survivor_lost", 25), ("right", 189)):
            self.assertFalse(h.criterion(dict(r, **{k: n})))
        self.assertTrue(h.criterion(dict(r, lost_also=210, survivor_lost=24, right=188)))


if __name__ == "__main__":
    unittest.main()
