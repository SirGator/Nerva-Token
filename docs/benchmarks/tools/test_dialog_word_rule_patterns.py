import math
import unittest
from collections import Counter

import dialog_word_rule_patterns as p


class RolePatterns(unittest.TestCase):
    def test_isolated_words_cancel_in_each_half(self):
        for coord in range(4):
            for axis in (0, 1):
                self.assertEqual(p.contrasts([int(ij[axis] == coord) for ij in p.GRID]), (0, 0))
        for a, b in ((1, 1), (3, -1), (0, 0), (0, 2)):
            z = [
                100 + i * 7 - j * 3 + (-1) ** (i + j) * (a if (j - i) % 4 < 2 else b)
                for i, j in p.GRID
            ]
            self.assertEqual(p.contrasts(z), (a, b))

    def test_energy_identity_and_no_context_cancellation(self):
        for xs in ([(0, 0)], [(1, 0)], [(1, -1)], [(2, 3), (-2, -3)], [(7, -1), (4, 9)]):
            rho, a, b = p.agreement(xs)
            shared = sum((x + y) ** 2 for x, y in xs)
            local = sum((x - y) ** 2 for x, y in xs)
            self.assertAlmostEqual(
                rho, (shared - local) / (shared + local) if shared + local else 0
            )
            self.assertTrue(-1 <= rho <= 1)
            self.assertAlmostEqual(a * a + b * b, (shared + local) / (2 * len(xs)))
        self.assertEqual(p.agreement([(1, 1), (-1, -1)]), (1, 1, 1))
        with self.assertRaises(ValueError):
            p.contrasts([0] * 15)
        with self.assertRaises(ValueError):
            p.contrasts([0] * 15 + [math.inf])

    def test_times_and_prefix_boundaries(self):
        for seed in p.l.SEEDS:
            code, _ = p.l.vocabulary(p.l.batches(seed, "cycle", 16))
            rows = list(p.prefixes(seed))
            self.assertEqual(Counter(t for t, _, _ in rows), {8: 16, 10: 16, 18: 16, 27: 192})
            self.assertEqual(len(set(rows)), 228)
            self.assertEqual(len(p.requests(seed).splitlines()), 240)
            for i, (t, text, pause) in enumerate(rows):
                self.assertEqual(t, 2 * len(code.encode(text)) + pause)
                if i >= 16:
                    self.assertTrue(text.startswith(rows[i % 16][1]))
                if i >= 48:
                    self.assertTrue(text.startswith(rows[32 + i % 16][1]))

    def test_rejects_misaligned_rows(self):
        inventory = [f"cell {i} input {i}" for i in range(p.PORTS)]
        inventory.extend(f"cell {i + p.PORTS} output {i}" for i in range(p.PORTS))
        inventory.extend(f"cell {i + 2 * p.PORTS} core -" for i in range(p.INTERNAL))
        for row in ("8 0", "7" + " 0" * p.SIZE):
            with self.assertRaisesRegex(ValueError, "misaligned"):
                p.pack(iter(inventory + ["--", row]), 16530)
