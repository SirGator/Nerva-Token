"""Synthetic check of H95 paired scoring and archive integrity."""

import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h95_density as analysis


def records():
    yield "\t".join(analysis.HEADER)
    for arm, phase, scene, bits, slot in product(analysis.ARMS, analysis.PHASES, range(8), range(8), range(3)):
        target = analysis.COLORS[(bits >> slot) & 1]
        pred = target if phase == "test" and arm == "Dense" else "Rot"
        margin = 1 if pred == target else -1
        yield f"128\t13501\t{arm}\t{phase}\t2\t{scene}\t{bits}\t{slot}\t{target}\t{pred}\t{margin}"


def source(lines):
    return SimpleNamespace(open=lambda **kwargs: io.StringIO("\n".join(lines)))


@patch.object(analysis, "SEEDS", {128: [13501]})
class DensityTests(unittest.TestCase):
    def test_pairs_with_one_changed_cue(self):
        rows, _ = analysis.read(source(records()))
        for slot in range(3):
            sparse = (128, 13501, "Sparse", "test")
            dense = (128, 13501, "Dense", "test")
            self.assertEqual(analysis.paired(rows, sparse, slot), (32, 0, 0, 0))
            self.assertEqual(analysis.paired(rows, dense, slot), (64, 32, 32, 1))
            rows[(*dense, 0, 1 << slot, slot)] = ("Rot", -1)
            self.assertEqual(analysis.paired(rows, dense, slot), (63, 31, 31, 31/32))

    def test_design_and_scores(self):
        lines = list(records())
        for field, value in ((0, "64"), (2, "X"), (4, "nan"), (8, "Blau"), (10, "-1"), (10, "2")):
            row = lines[1].split("\t")
            row[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                analysis.read(source([lines[0], "\t".join(row), *lines[2:]]))
        for bad in (lines[:-1], [*lines, lines[1]]):
            with self.assertRaises(ValueError):
                analysis.read(source(bad))
