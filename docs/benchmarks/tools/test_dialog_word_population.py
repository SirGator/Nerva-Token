import unittest
from collections import Counter

import dialog_word_population as p


class Population(unittest.TestCase):
    def test_sign_obstruction_and_construction(self):
        for a, b in [((4, 3, 2), (4, 2, 1)), ((0, 2, 5), (0, 1, 2))]:
            same, delta, gaps = p.afferents(a, b, [1, 7, 0], [1, 1, 6])
            self.assertTrue(same)
            self.assertEqual(delta, 1)
            self.assertEqual(gaps, [0.0, 0.0, 0.0])
            same, _, gaps = p.afferents(a, b[::-1], [1, 7, 0], [1, 1, 6])
            self.assertFalse(same)
            self.assertGreater(gaps[0], 0)
            self.assertEqual(gaps[2], 0)
        with self.assertRaises(ValueError):
            p.afferents((2, 2, 1), (3, 2, 1), [1], [2])
        with self.assertRaises(ValueError):
            p.afferents((3, 2, 1), (3, 2, 1), [1], [-1])

    def test_training_threshold_cannot_move_with_the_test_word(self):
        calibration = p.intervals(([(1, -5), (2, -6)], [(0, 1), (-1, 2)]))
        fixed = p.choose(calibration)
        self.assertEqual(fixed, (1, -1, -2))
        self.assertEqual(p.margin(fixed, calibration), 3)
        shifted = p.intervals(([(1, 0), (2, -1)], [(0, 6), (-1, 7)]))
        self.assertEqual(p.margin(fixed, shifted), -2)
        self.assertEqual(p.margin(p.choose(shifted), shifted), 3)
        self.assertEqual(p.choose(p.intervals(([(1, 1)], [(0, 0)]))), (0, 1, 0.5))
        self.assertIsNone(p.choose(p.intervals(([(2 * p.EPS,)], [(0,)]))))
        self.assertEqual(p.separation([2, 4], [1, 3]), 0)
        self.assertEqual(p.separation([2, 4], [1, 2]), 0)
        with self.assertRaises(ValueError):
            p.intervals(([(1, 2)], [(1,)]))

    def test_disjoint_initials_for_each_suffix(self):
        seed = 16768
        _, _, code, _ = p.p.m.prepare(seed, "changes")
        familiar, novel = [list(p.pairs(seed, code, known)) for known in (True, False)]
        counts = Counter((i, j) for _, _, i, j in familiar)
        self.assertEqual(counts, Counter((i, j) for _, _, i, j in novel))
        self.assertEqual(list(counts.values()), [2] * 12)
        self.assertFalse(
            {x for a, b, _, _ in familiar for x in (a, b)}
            & {x for a, b, _, _ in novel for x in (a, b)}
        )
        for known in (True, False):
            rows = list(p.stream(seed, code, known))
            self.assertEqual(len(rows), 1008)
            self.assertEqual(len(set(p.requests(rows).splitlines())), len(rows))
            for step, _, _, _, _, _, _, gap, text in rows:
                self.assertEqual(step, len(code.encode(text)) + 1)
                self.assertIn(gap, (3, 4, 5))

    def test_inventory_uses_stable_ids_and_execution_order(self):
        cells = [f"cell {100 + n} input {n}" for n in range(67)]
        cells += [f"cell {n} core -" for n in reversed(range(32))]
        cells += [f"cell {200 + n} output {n}" for n in range(67)]
        edges = [f"contact {n} {k} 0.25" for n in range(67) for k in range(24)]
        ports = [5, 4, 3, 2, 1, 0]
        core, select, weights = p.inventory(iter(cells + edges + ["--"]), ports)
        self.assertEqual(core, list(reversed(range(32))))
        self.assertEqual(select, ports + list(range(67, 99)))
        self.assertEqual(weights[0], [0] * 8 + [0.25] * 24)
        for damaged in (
            cells + edges + [edges[0], "--"],
            cells + edges,
            cells + edges[1:] + ["contact 0 202 1", "--"],
        ):
            with self.assertRaises(ValueError):
                p.inventory(iter(damaged), ports)
