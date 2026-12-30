import unittest
from collections import Counter

import dialog_identifier_contrast as c


class IdentifierContrast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = c.samples("plain")
        cls.sham = c.samples("unrelated")

    def test_same_pairs_change_their_partner_only(self):
        for i in range(0, 2 * c.N, 32):
            a = self.rows[i : i + 32]
            b = self.sham[i : i + 32]
            self.assertEqual(Counter(a), Counter(b))
            self.assertEqual(a[:16], b[:16])
            self.assertEqual(a[0:16:2], a[1:16:2])
            self.assertEqual(a[16::2], b[16::2])
            for x, y, z in zip(a[16::2], a[17::2], b[17::2], strict=True):
                self.assertEqual((x.op, x.n, x.name), (y.op, y.n, y.name[::-1]))
                self.assertNotEqual(x.name, z.name[::-1])
                self.assertNotEqual(x.name[0], z.name[0])
        self.assertEqual(c.ARMS["first"], c.ARMS["unrelated"])

    def test_training_text_exposure_and_vocabulary_are_matched(self):
        ref = list(c.mirror.samples("aligned"))
        source = [ref[int(x)] for x in c.mirror.selection().splitlines()]
        self.assertEqual(source, [self.rows[int(x)] for x in c.selection().splitlines()])
        schedule = c.lessons()
        for k, ranges in enumerate(schedule):
            self.assertEqual(ranges, schedule[k % 2])
            self.assertEqual(len(ranges), 336)
            self.assertTrue(all(b - a == 32 and a % 32 == 0 for a, b in ranges))
        indices = [i for e in schedule[:2] for a, b in e for i in range(a, b)]
        self.assertEqual(sorted(indices), list(range(2 * c.N)))
        self.assertEqual(Counter(self.rows), Counter(ref + ref))
        holdout = c.cases()[-512:]
        self.assertTrue({q.name for q in holdout}.isdisjoint(x.name for x in self.rows))
        self.assertEqual(len({q.key for q in c.cases()}), 5376 + 512)

    def test_budget_requires_all_masses(self):
        settings = ["4", "2", "--ordered", "--contrast-prefix", "1", "4", "1"]
        dataset = [("A", "b"), ("B", "a")]
        stamp = c.p.sha("A\tb\nB\ta\n")
        meta = {
            "settings": settings,
            "training_sha256": stamp,
            "bytes": 1,
            "peak_rss_kib": 1,
            "cpu_s": 1,
            "elapsed_s": 1,
        }
        log = [
            {
                "update": i,
                "epoch": i,
                "phase": name,
                "targets": 2 * i,
                "transitions": 4 * i,
                "train_objective": 1.0,
                "interval_mass": 6,
                "neurons": 32,
                "edges": 304,
                "born": 0,
                "relays": 0,
                "formed": 0,
                "pruned": 0,
                "retired": 0,
            }
            for i, name in enumerate(
                ("Development", "Consolidation", "FineTuning", "FineTuning"), 1
            )
        ]

        def check():
            c.base.audit.inspect_run(meta, log, [], dataset, [], "practice")

        check()
        for bad in (0, 1, 3, 7, 10):
            log[-1]["interval_mass"] = bad
            with self.assertRaises(ValueError):
                check()
