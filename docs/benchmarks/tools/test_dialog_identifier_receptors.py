import unittest

import dialog_identifier_receptors as rec


class Receptors(unittest.TestCase):
    def test_equal_budget_and_reference(self):
        ref = rec.p.recipe(16464)
        self.assertEqual(rec.recipe(16464, 0), ref)
        core, degree = map(int, ref[3:5])
        self.assertEqual(core * ((degree + 1) // 2), 3200)
        for k in rec.COUNTS[1:]:
            self.assertEqual(rec.recipe(16464, k), ref + ["--input-feedback", k])
            self.assertGreaterEqual(3200 - 514 * k, 0)
        for invalid in (-1, 5, 7):
            with self.assertRaises(ValueError):
                rec.recipe(16464, invalid)

    def test_both_endings_and_budget_after_alternating_halves(self):
        self.assertEqual(rec.p.budget(), (6109254, 963486))
        for lesson in rec.p.lessons("mix"):
            seen = [j % 8064 for a, b in lesson for j in range(a, b)]
            self.assertEqual(sorted(seen), list(range(8064)))
