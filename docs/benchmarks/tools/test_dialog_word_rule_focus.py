import unittest
from collections import Counter

import dialog_word_rule_focus as t


class VerbOrder(unittest.TestCase):
    def test_anchors_and_missing_verbs(self):
        starts = Counter()
        for seed in t.SEEDS:
            v = t.order(seed, "one")[0]
            starts[v] += 1
            self.assertTrue(all(t.l.group(seed, v, j) != "test" for j in range(4)))
            b = t.order(seed, "restricted")[0]
            self.assertEqual(sum(t.l.group(seed, b, j) == "test" for j in range(4)), 2)
            self.assertEqual(t.order(seed, "one")[:128], t.order(seed, "late")[-128:])
            self.assertEqual(t.order(seed, "one")[128:], t.order(seed, "late")[:-128])
        self.assertEqual(starts, {i: 1 for i in range(4)})

    def test_same_batches_phases_contrasts(self):
        seed = 16531
        baseline = t.batches(seed, "mixed")
        self.assertEqual(len(baseline), 2160)
        old = t.l.batches(seed, "bridge")

        def contrasts(rows):
            return Counter(
                (a, b) for batch in rows for a, b in zip(batch[::2], batch[1::2], strict=True)
            )

        self.assertEqual(contrasts(old), contrasts(baseline))
        self.assertEqual(
            sum(n for (a, b), n in contrasts(baseline).items() if a.answer != b.answer), 19440
        )
        for plan in t.PLANS:
            series = t.batches(seed, plan)
            t.compare_schedule(seed, series, baseline)
            for i, v in enumerate(t.order(seed, plan)):
                k = t.FIRST + 2 * i
                words = [q.prompt.split(" Wort. ")[1] for batch in series[k : k + 2] for q in batch]
                self.assertEqual(len(set(words)), 24)
                self.assertEqual(words[::2], words[1::2])
                self.assertTrue(
                    all(
                        q.prompt.startswith(t.l.VERBS[v] + " ")
                        for batch in series[k : k + 2]
                        for q in batch
                    )
                )
        bad = baseline.copy()
        bad[16], bad[17] = bad[17], bad[16]
        with self.assertRaises(ValueError):
            t.compare_schedule(seed, bad, baseline)
        with self.assertRaises(ValueError):
            t.compare_schedule(seed, old, baseline)
