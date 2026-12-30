import unittest

import dialog_word_serial_capacity as d


class CapacityTest(unittest.TestCase):
    def test_equal_edge_counts(self):
        self.assertEqual(
            list(map(d.dimensions, d.SIZES)), [(86, 1005), (86, 1329), (122, 1329), (122, 1761)]
        )
        for seed in d.e.x.SEEDS:
            base = d.e.settings(seed, "wide")
            self.assertEqual(base, d.settings(seed, "wide"))
            for arm in d.ARMS:
                args = d.settings(seed, arm)
                self.assertEqual(args[:3] + args[5:], base[:3] + base[5:])
                self.assertEqual(tuple(map(int, args[3:5])), d.SIZES[arm])

    def test_effects(self):
        self.assertEqual(
            d.effects({"small": 50, "wide": 80, "sparse": 60, "dense": 82}), (10, 2, -8)
        )


if __name__ == "__main__":
    unittest.main()
