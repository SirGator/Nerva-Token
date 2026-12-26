"""Synthetic H83 decoding checks for class imbalance and negative controls."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h83_decode as decode


def sample():
    for seed, kind, feature in product(decode.SEEDS, decode.KINDS, decode.FEATURES):
        before = feature == "Before"
        yield dict(seed=seed, kind=kind, feature=feature, trials=972, old=486,
                   new=324 if before else 729, direct_same=0, direct_change=648,
                   compare_same=324, compare_change=0 if before or seed == 11401 else 72)


def source(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, decode.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return SimpleNamespace(open=lambda **kwargs: io.StringIO(buf.getvalue()))


class DecodeTests(unittest.TestCase):
    def test_cli_and_strict_balanced_wins(self):
        with patch("sys.argv", ["report", "input"]), patch.object(decode, "Path", return_value=source(sample())), \
                patch("sys.stdout", new_callable=io.StringIO) as out:
            decode.main()
        rows = list(csv.DictReader(out.getvalue().splitlines(), delimiter="\t"))
        self.assertEqual(len(rows), 9)
        before, after = rows[:2]
        self.assertEqual(before["n"], "9720")
        self.assertEqual(before["new_pct"], "33.333")
        self.assertEqual(before["compare_better_graphs"], "0")
        self.assertEqual(after["direct_balanced_pct"], "50.000")
        self.assertEqual(after["compare_change_pct"], "10.000")
        self.assertEqual(after["compare_balanced_pct"], "55.000")
        self.assertEqual(after["compare_better_graphs"], "9")

    def test_counts_and_design(self):
        rows = list(sample())
        for change in (dict(trials=971), dict(old=-1), dict(new=325),
                       dict(direct_same=1), dict(compare_change=1), dict(kind="Invalid"),
                       dict(feature="After", direct_change=649), dict(feature="After", compare_same=325),
                       dict(feature="After", old=972, new=972)):
            i = 1 if change.get("feature") == "After" else 0
            with self.subTest(change=change), self.assertRaises(ValueError):
                decode.read(source([*rows[:i], dict(rows[i], **change), *rows[i+1:]]))
        for bad in (rows[:-1], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                decode.read(source(bad))
