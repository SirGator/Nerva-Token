import unittest

import dialog_word_delay_range as x


class RangeTest(unittest.TestCase):
    def test_equal_anchors_and_unseen_odd_durations(self):
        for arm, control in [("short-r6", "spread-more"), ("short-r4", "spread-learn")]:
            self.assertEqual(x.plan(16530, arm), x.a.plan(16530, control))
        for name, cfg in x.ARMS.items():
            spans = cfg[2]
            self.assertTrue(set(spans).issubset(x.t.d.DELAYS))
            self.assertFalse(any(n % 2 for n in spans))
            self.assertEqual(len(spans) * (x.t.budget(cfg) // 24), sum(spans) * 2448)
            self.assertEqual(
                max(spans), {"short": 8, "medium": 16, "long": 32, "wide": 64}[name.split("-")[0]]
            )
