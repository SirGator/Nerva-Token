import unittest
from collections import Counter

import dialog_word_rule_spacing as x


class Spacing(unittest.TestCase):
    def test_identical_questions_and_complementary_instructions(self):
        seed = 16531
        seen = set(x.s.n.names(seed, x.s.r.BALANCED))
        repeat = {a * 2 for a in x.r.LETTERS}
        for plan in x.PLANS:
            rows = x.batches(seed, plan, 120)
            observed = Counter()
            for group in rows:
                self.assertEqual(len(group), 24)
                for i, (l, r) in enumerate(zip(group[:12], group[12:], strict=True)):
                    self.assertEqual(l.prompt[-3:], r.prompt[-3:])
                    name = l.prompt[-3:-1]
                    observed[name] += 1
                    if i == 0 or len(l.prompt) == 4:
                        left, right = int(l.prompt[0]) - 1, int(r.prompt[0]) - 1
                        self.assertEqual(left + right, 1)
                    self.assertEqual(l.answer, name[left] + ".")
                    self.assertEqual(r.answer, name[right] + ".")
            self.assertEqual(set(observed), seen if plan == "distinct" else seen | repeat)
            self.assertEqual(len(set(observed.values())), 1)

    def test_permutation_and_timings(self):
        a, b = (x.batches(16530, plan, 120) for plan in ("stages", "shuffle"))
        self.assertNotEqual(a, b)
        self.assertEqual(Counter(a), Counter(b))
        control = list(x.schedules(16530, 120))
        for j, stage in enumerate(x.STAGES):
            block = control[j * 30 : (j + 1) * 30]
            self.assertEqual(Counter(len(at) for at, _ in block), Counter(stage * 3))
        self.assertEqual({at for at, _ in control[:30]}, {(0, 3, 6, 9)})
        with self.assertRaises(ValueError):
            list(x.schedules(16530, 30))
