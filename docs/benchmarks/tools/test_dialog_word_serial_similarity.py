import unittest
from collections import Counter

import dialog_word_serial_similarity as a


class SimilarityTest(unittest.TestCase):
    def test_equal_bundles_and_common_tail(self):
        parts, by = a.plans(17035)
        self.assertEqual(Counter(a.similarity(g) for g in parts["novel"]), dict(enumerate(a.SIZES)))
        baseline = by["feedback"]
        front = by["similar"][:1180]
        for arm in a.ARMS:
            self.assertEqual(len(by[arm]), 4720)
            self.assertEqual(Counter(by[arm][:1180]), Counter(front))
            self.assertEqual(by[arm][1180:], baseline[1180:])
        for name in ("similar", "different"):
            cats = [
                next(iter({a.similarity(row[i : i + 4]) for i in range(0, len(row), 4)}))
                for row in by[name][:1180]
            ]
            self.assertEqual(cats, sorted(cats, reverse=name == "similar"))
            self.assertEqual(Counter(cats), {0: 700, 1: 420, 2: 60})
        self.assertNotEqual(front, by["shuffled"][:1180])

    def test_mismatch_rejected(self):
        g = a.x.block("ABC", "ABD", "late")
        self.assertEqual(a.similarity(g), 2)
        self.assertRaises(ValueError, a.similarity, g[::-1])


if __name__ == "__main__":
    unittest.main()
