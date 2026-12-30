import unittest
from collections import Counter

import dialog_word_stream_practice_check as check

t = check.t


class ComparisonLessons(unittest.TestCase):
    def test_control_reproduces_and_mixed_preserves_exact_batches(self):
        s = 16531
        control = t.batches(s, "near")
        self.assertEqual(control, t.x.batches(s))
        raw = check.batches(s, "switch")
        mixed = check.batches(s, "mixed")
        self.assertEqual(len(raw), 2448)
        self.assertEqual(Counter(mixed), Counter(raw))
        self.assertNotEqual(raw, mixed)
        self.assertEqual(
            Counter(q for batch in raw[:1224] for q in batch),
            Counter(q for batch in control[1224:] for q in batch),
        )
        known = set(t.d.e.n.names(s, t.r.BALANCED))
        for i, batches in enumerate((raw[:1224], raw[1224:])):
            pairs = Counter()
            for batch in batches:
                self.assertEqual(
                    Counter(
                        (a.answer, b.answer) for a, b in zip(batch[::2], batch[1::2], strict=True)
                    ),
                    {(a, b): 3 for a in ("1.", "2.") for b in ("1.", "2.")},
                )
                for q in batch:
                    a, b = q.prompt.split("?")
                    self.assertTrue(a in known and b in known)
                    self.assertEqual(q.answer, "1." if a == b else "2.")
                    if a != b:
                        pairs[a, b] += 1
            if i:
                self.assertEqual(set(pairs.values()), {48})
                self.assertEqual(len(pairs), 18 * 17)
            else:
                self.assertEqual(len(pairs), 18 * 5)
                for (a, b), n in pairs.items():
                    self.assertTrue(a[::-1] == b or a[0] == b[0] or a[1] == b[1])
                    self.assertEqual(n, 408 if a[::-1] == b else 102)

    def test_length_and_plasticity_are_separate(self):
        for n in (2, 8):
            fixed = t.settings(16531, ("light", "near", n))
            growth = t.settings(16531, ("growth", "switch", n))
            self.assertEqual(fixed, t.x.settings(16531, ("light", 2, 1, n)))
            self.assertEqual(
                [("fixed", "plastic")],
                [(a, b) for a, b in zip(fixed, growth, strict=True) if a != b],
            )
        with self.assertRaises(ValueError):
            t.h.controls({"runs": []}, {"runs": []}, {"runs": []})

    def test_decision_is_paired_by_graph(self):
        z = [0] * 20
        self.assertEqual(check.contrast([100] * 13 + [0] * 7, z, 1152), (1300, 13, 7, False))
        self.assertEqual(check.contrast([80] * 14 + [32] + [0] * 5, z, 1152), (1152, 15, 5, True))
        self.assertFalse(check.contrast([80] * 14 + [31] + [0] * 5, z, 1152)[3])
        with self.assertRaises(ValueError):
            check.contrast(z, z[:-1], 1152)
