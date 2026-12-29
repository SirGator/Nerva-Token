import unittest

import dialog_word_rhythm as x
import dialog_word_suffix as tail


class TimingTest(unittest.TestCase):
    def test_only_clock_and_specified_syllables_change(self):
        seed = 16530
        _, _, code, _ = tail.prepare(seed, "finish")
        rows = list(x.panel(seed))
        self.assertEqual(len(rows), 192)
        self.assertEqual(len({a[2] for a in rows}), 192)
        for i, row in enumerate(rows):
            animal, same, text, a, b = row
            self.assertEqual(same, i % 4 in (0, 3))
            self.assertEqual(
                text[a : a + 6],
                text[b : b + 6]
                if same
                else text[b : b + 2] + text[b + 4 : b + 6] + text[b + 2 : b + 4],
            )
            for start, mask in zip((a, b), (2, 1), strict=True):
                other = rows[i ^ mask]
                self.assertEqual(other[0], animal)
                self.assertNotEqual(other[1], same)
                self.assertEqual(
                    other[2],
                    text[: start + 2]
                    + text[start + 4 : start + 6]
                    + text[start + 2 : start + 4]
                    + text[start + 6 :],
                )
            L = [(name, len(code.encode(prefix)), n) for name, prefix, n, suffix in x.streams(row)]
            self.assertEqual([j[0] for j in L], list(x.RHYTHMS))
            self.assertEqual([j[-1] for j in L], [0] + [1] * 6)
            for k in (1, 4):
                stop = L[k][1]
                self.assertEqual([j[1] for j in L[k : k + 3]], [stop, stop - 2, stop - 1])
        self.assertEqual(len(list(x.requests(seed, code))), 192 * 7)

    def test_timing_invariance_is_not_enough(self):
        def probe(select):
            grid = []
            for j in range(4):
                target = int(j in (0, 3))
                row = {}
                for kind in x.RHYTHMS:
                    val = select(target, kind)
                    row[kind] = (val, val == target, 2 * val - 1)
                grid.append(row)
            return x.assess(grid)

        fixed = probe(lambda t, k: 1)
        ideal = probe(lambda t, k: t)
        brittle = probe(lambda t, k: 1 - t if k == "question-before" else t)
        self.assertEqual(fixed["pairs", "all"], 0)
        self.assertEqual(ideal["pairs", "all"], 2)
        self.assertEqual(brittle["pairs", "all"], 0)
        for site in x.SITES:
            self.assertEqual(fixed[site, "swap"], 0)
            self.assertEqual(ideal[site, "swap"], 4)
            self.assertEqual(ideal[site, "shift"], 0)
            self.assertEqual(ideal[site, "signed"], 4)
        self.assertEqual(brittle["question", "shift"], 4)
        self.assertEqual(brittle["definition", "shift"], 0)
