import unittest

import dialog_assistant_name_parts as p


class PartsTest(unittest.TestCase):
    def test_equal_input_count_under_choice_of_either_word(self):
        tables = p.panels()
        for row in zip(*tables.values(), strict=True):
            plain, left, right, both = row
            parts, bit, _ = p.pieces(plain)
            self.assertEqual(len(set(sum(parts, ()))), 4)
            self.assertEqual(plain.answer, parts[bit][0])
            self.assertEqual((left, right)[bit].answer, both.answer)
            self.assertEqual((left, right)[1 - bit].answer, plain.answer)
            self.assertEqual(both.answer, "".join(parts[bit]))

    def test_required_start_is_a_separate_event(self):
        q = p.panels()["left"][0]
        ids = p.port_ids(p.trainer.expected_ports())
        letters, _, _ = p.pieces(q)
        a, b = letters[0]
        label, r = p.count(q, {"ids": [ids[a], 1], "stop": "stop", "text": a}, 1, ids)
        self.assertEqual((label, r["first"], r["early"], r["right"]), ("target", 1, 1, 0))
        _, r = p.count(q, {"ids": [ids[a], ids[b], 1], "stop": "stop", "text": a + b}, 1, ids)
        self.assertEqual((r["first"], r["early"], r["follows"], r["right"]), (1, 0, 1, 1))

    def test_criterion_is_not_just_the_number_of_false_completions(self):
        other = {"right": 48}
        target = {"first": 24, "early": 18, "right": 6}
        self.assertTrue(p.criterion(target, other))
        self.assertFalse(p.criterion(dict(target, first=23), other))
        self.assertFalse(p.criterion(dict(target, early=17), other))
        self.assertFalse(p.criterion(target, {"right": 29}))


if __name__ == "__main__":
    unittest.main()
