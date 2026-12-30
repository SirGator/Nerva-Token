"""Descriptive recovery histories have to follow the same cases across all four endpoints."""
from unittest import TestCase

from recovery.lineage import events, four_points, persistence
from recovery_lineage import summarize


class HistoryTests(TestCase):
    def test_equal_totals_do_not_imply_preservation(self):
        panels = [dict(x=True, y=True, z=False), dict(y=True, z=True, x=False),
                  dict(z=False, y=True, x=True)]
        result = persistence([0, 1, 4], panels)
        self.assertEqual(result["initial"], 2)
        self.assertEqual(result["retained"], [2, 1, 2])
        self.assertEqual(result["uninterrupted"], [2, 1, 1])
        self.assertEqual(result["end"], 1.)
        self.assertEqual(result["every"], .5)
        self.assertEqual(result["regained"], .5)
        self.assertEqual(result["first_minimum"], 1)
        self.assertEqual(result["auc"], .75)
        self.assertEqual(result["uninterrupted_auc"], .5625)

    def test_undefined_and_tied_minima(self):
        empty = persistence([0, 1], [dict(a=False), dict(a=True)])
        for k in ("minimum", "first_minimum", "auc", "every", "regained"):
            self.assertIsNone(empty[k])
        full = persistence([0, 12], [dict(a=True)]*2)
        self.assertEqual(full["first_minimum"], 0)

    def test_clock_and_identity_checks_include_empty_sets(self):
        for x, y in (([0], [{}]), ([1, 2], [{}, {}]), ([0, 0], [{}, {}]),
                     ([0, 1], [{}, dict(b=True)]), ([0, 1], [dict(a=False), dict(a=1)])):
            with self.assertRaises(ValueError):
                persistence(x, y)
        with self.assertRaises(ValueError):
            four_points({}, {}, {}, dict(a=True))

    def test_durable_returns_have_distinct_denominators(self):
        paths = ["1010", "1011", "1011", "1001", "1111", "0001", "0101"]
        cases = [{i:path[t] == "1" for i, path in enumerate(paths)} for t in range(4)]
        counts = four_points(*cases)
        self.assertEqual(counts["1011"], 2)
        self.assertEqual(sum(counts.values()), len(paths))
        rates = events(counts)
        self.assertEqual(rates["third_given_loss"]["rate"], 3/4)
        self.assertEqual(rates["third_and_final_given_loss"]["rate"], 2/4)
        self.assertEqual(rates["final_given_return"]["rate"], 2/3)
        self.assertEqual(rates["persistent_given_first"]["rate"], 1/5)
        self.assertEqual(rates["final_given_second_lost"]["rate"], 1)
        self.assertEqual(rates["first_success_at_end"]["rate"], 1)
        self.assertIsNone(events(four_points({}, {}, {}, {}))["third_given_loss"]["rate"])

    def test_incomplete_or_duplicate_data(self):
        with self.assertRaises(ValueError):
            events({"1011": 1})
        r = dict(seed=18440, metric="paths", domain="B", branch="A-B-A-B", task="fact", unit="items")
        for rows in ([r], [r, r]):
            with self.assertRaises(ValueError):
                list(summarize(rows, False))
