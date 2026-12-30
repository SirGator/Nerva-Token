import unittest

import dialog_assistant_year_change as y
from dialog_coverage import Port


class YearChangeTest(unittest.TestCase):
    def setUp(self):
        self.q = y.b.t.Case("read-0", "read", "Im Jahr 1971.\nWann?", "1971")
        self.ports = [Port(0, 0, b""), Port(0, 1, b"")] + [
            Port(4, 2, str(k).encode()) for k in range(10)
        ]

    def test_change_only_one_digit(self):
        for k, expected in enumerate(("2971", "1471", "1921", "1976")):
            p = y.variant(self.q, k)
            self.assertEqual(p.answer, expected)
            self.assertEqual(p.prompt, f"Im Jahr {expected}.\nWann?")
            self.assertEqual(y.variant(p, k).prompt, self.q.prompt)
        for text in ("1971 and 1971", "Ohne Jahr\n1971"):
            self.assertRaises(ValueError, y.variant, y.replace(self.q, prompt=text), 0)

    def test_match_one_port_and_time(self):
        self.assertEqual(y.delta([8, 3, 7], [8, 4, 7], 3, 4), 2)
        for other in ([9, 4, 7], [8, 3, 7], [8, 4, 7, 5], [8, 2, 7]):
            self.assertRaises(ValueError, y.delta, [8, 3, 7], other, 3, 4)
        self.assertEqual(y.digit_ids(self.ports)["1"], 3)
        self.assertRaises(ValueError, y.digit_ids, self.ports[:-1])
        self.assertRaises(ValueError, y.digit_ids, self.ports + self.ports[-1:])

    def test_relative_preference_with_third_winner(self):
        left, right = (3, 1, 1.3, 1.0, 1.7), (7, 2, 1.8, 1.0, 2.1)
        hits, delta = y.s.decision(
            [], 3, 4, (left, right), [{"ids": [3]}, {"ids": [7]}], 12, "intact"
        )
        self.assertTrue(hits["direction"])
        self.assertAlmostEqual(delta, 1.1)
        self.assertFalse(hits["both"])
        self.assertTrue(hits["outsider"])


if __name__ == "__main__":
    unittest.main()
