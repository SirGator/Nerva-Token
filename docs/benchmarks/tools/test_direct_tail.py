import unittest

from direct_tail import ARMS, selection


class SelectionTests(unittest.TestCase):
    def test_val_only_order_and_per_graph_guard(self):
        results = {a: [(31, 1, .2)] * 3 for a in ARMS}
        self.assertEqual(selection(results), ("paired", False))
        results["balanced"] = [(34, 1, .2)] * 3
        self.assertEqual(selection(results), ("balanced", True))
        results["reversed"] = [(34, 2, .4)] * 3
        self.assertEqual(selection(results), ("reversed", True))
        results["crossed"] = [(34, 2, .3)] * 3
        self.assertEqual(selection(results), ("crossed", True))
        results["paired"] = [(30, 2, .8), (40, 2, .7), (40, 2, .1)]
        self.assertEqual(selection(results), ("paired", False))


if __name__ == "__main__":
    unittest.main()
