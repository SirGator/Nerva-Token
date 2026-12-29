import unittest
from collections import Counter

import dialog_mirror as x


class MirrorTest(unittest.TestCase):
    def test_matched_budget_and_shift(self):
        a, b = [list(x.samples(arm)) for arm in x.ARMS]
        self.assertEqual(len(a), 10752)
        self.assertEqual(Counter(a), Counter(b))
        ids = set(map(int, x.selection().splitlines()))
        self.assertEqual(len(ids), 5376)
        for k in range(0, len(a), 32):
            self.assertEqual(a[k : k + 24], b[k : k + 24])
            self.assertTrue(all(i in ids for i in range(k, k + 16)))
            j = (k + 5376) % len(a)
            self.assertEqual(b[k + 24 : k + 32], a[j + 24 : j + 32])
            for q, v in zip(a[k + 16 : k + 24], a[k + 24 : k + 32], strict=True):
                self.assertEqual((q.key, q.n, q.name[::-1], q.op), (v.key, v.n, v.name, v.op))
                self.assertNotEqual(q.name, v.name)
                self.assertEqual(q.answer[2:], v.answer[2:])

    def test_german_ob_outside_the_name_is_preserved(self):
        q = x.base.p.Program("example", "Prüfe, ob ob größer als 3 ist.", "train", "ob", ">", 3)
        template = x.replace(q, prompt="Prüfe, ob x größer als 3 ist.", name="x")
        v = x.reverse(q, template)
        self.assertEqual((v.prompt, v.answer), ("Prüfe, ob bo größer als 3 ist.", "bo > 3"))
        with self.assertRaises(ValueError):
            x.reverse(q, q)


if __name__ == "__main__":
    unittest.main()
