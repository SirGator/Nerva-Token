import unittest

import dialog_word_rule_partners as p


class FixedComparisons(unittest.TestCase):
    def test_only_contrast_order_changes(self):
        for seed in (17008, 17027):
            base = p.settings(seed, p.ARMS["plain"])
            for name in ("verb", "rank", "both"):
                self.assertEqual(p.settings(seed, p.ARMS[name])[:-6], base)
            widths = p.a.widths(seed)
            rows = p.a.batches(seed, "verb")
            self.assertEqual({len(batch) for batch in rows}, {24})
            self.assertEqual(len(widths), 2160)
            for pair in (p.VERB, p.RANK):
                mass = [p.mass(v, n, pair) for v, n in zip(rows, widths, strict=True)]
                self.assertEqual(sum(mass), 19440)
                self.assertEqual(mass, [p.a.mass(v, n) for v, n in zip(rows, widths, strict=True)])

    def test_corrupted_pairing_does_not_count(self):
        batch = p.a.batches(17008, "verb", 12)[0]
        width = p.a.widths(17008, 12)[0]
        for order in [(0, 1, 1, 3), (0, 3, 1, 2)]:
            with self.assertRaises(ValueError):
                p.mass(batch, width, order)

    def test_absolute_quality_and_paired_gains_are_separate(self):
        by = {}
        for i in p.SEEDS:
            for a in p.ARMS:
                by[i, a] = {"joint": 54 if a == "verb" else 45, p.q.SINGLE: 11, p.q.ROWS: 116}
        result = p.evaluate(by)
        self.assertTrue(result["verb"][-1])
        self.assertFalse(result["verb-plain"][-1])
        self.assertTrue(result["verb-rank"][-1])
        self.assertFalse(result["both-plain"][-1])
