"""Check mask encoding, strict recall bounds and H70-K intersections."""

from collections import defaultdict
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h70_robust_report as report


def read(lines):
    text = "\t".join(report.HEADER) + "\n" + "\n".join(lines)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(text))])


class RobustTests(unittest.TestCase):
    def test_intersect_before_pooling_graphs_and_repetitions(self):
        masks = {}
        for s, rep in product((2201, 2202), (1, 2, 3)):
            arm = f"Open-D4-{rep}"
            bit = 1 << (239 - (s - 2201) * 3 - (rep - 1))
            masks[s, 0, arm] = bit | 1
            for f in (2301, 2302, 2303):
                masks[s, f, arm] = bit | 2 | (1 if f != 2303 else 4)
        self.assertEqual(report.totals(masks, [2201, 2202], [2301, 2302, 2303], "Open", "D4"),
                         (1440, 12, 12, 6))

    def test_design_and_reference_bounds(self):
        cells = product(report.diversity.SEEDS, report.FILLERS, report.diversity.ARMS)
        lines = [f"{s}\t{f}\t{a}\t{1:060x}" for s, f, a in cells]
        prior = defaultdict(lambda: {"before_all": 8})
        with patch.object(report.diversity, "read", return_value=prior):
            self.assertEqual(len(read(lines)), 5460)
            for f, delay in ((2301, 0), (2316, 64), (2404, 64)):
                key = (2201, f, delay, "Open-Legacy")
                prior[key] = {"before_all": 0}
                with self.assertRaisesRegex(ValueError, "exceed"):
                    read(lines)
                prior[key] = {"before_all": 4}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(lines + lines[:1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read(lines[:-1])

    def test_rejects_noncanonical_hex(self):
        for value in ("0" * 59, "0" * 61, "F" * 60, "z" * 60, " " + "0" * 59):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "invalid strict mask"):
                read([f"2201\t0\tOpen-Legacy\t{value}"])
