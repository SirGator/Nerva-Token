import unittest
from collections import Counter
from pathlib import Path

import dialog_identifier_compound_letters as t


class Endings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = t.r.read(
            Path(t.__file__).resolve().parents[1] / "dialog-lexicon/cues-16464.json.gz"
        )
        cls.groups = t.groups(cls.previous)

    def test_equal_delay_and_only_two_variable_positions(self):
        codes = {}
        counts = Counter()
        for (prefix, n), items in self.groups.items():
            for tail, i, a, b in items:
                ids = self.previous["inventory"]["inputs"][i]
                head = ids[: n - 1] + [t.IDS[a]]
                end = [t.IDS[b]] + ids[n + 1 :]
                self.assertEqual(head, codes.setdefault(prefix, head))
                self.assertEqual(end, codes.setdefault(tail, end))
                self.assertEqual(
                    prefix.encode(), bytes.fromhex("".join(t.s.vocabulary()[j] for j in head))
                )
                self.assertEqual(
                    tail.encode(), bytes.fromhex("".join(t.s.vocabulary()[j] for j in end))
                )
                counts[i, a, b] += 1
        self.assertEqual(len(counts), 6144)
        self.assertEqual(set(counts.values()), {1})
        t.check_partition(self.groups, self.previous, codes)
        prefix, n = next(iter(self.groups))
        codes[prefix][-2] = 100
        with self.assertRaises(ValueError):
            t.check_partition(self.groups, self.previous, codes)
