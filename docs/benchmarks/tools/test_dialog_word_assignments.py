import unittest
from collections import Counter

import dialog_word_assignments as a


class Assignments(unittest.TestCase):
    def test_change_only_pairings_within_batches(self):
        for part in ("order", "changes"):
            for raw in a.m.half(16530, part, 1)[:20]:
                q, d, s = [a.rearrange(raw, k) for k in ("question", "definition", "shift")]
                for g in (q, d, s):
                    self.assertEqual(Counter(g), Counter(raw))
                    self.assertEqual(
                        [x.answer for x in g], ["4.", "?.", "2.", "?.", "4.", "2."] * 4
                    )
                self.assertEqual(q[0::2], s[0::2])
                for i in range(0, 24, 2):
                    self.assertEqual(q[i].prompt.split(" ")[-1], q[i + 1].prompt.split(" ")[-1])
                    if i % 6 != 4:
                        self.assertEqual(q[i + 1], d[i + 1])
                        self.assertEqual(s[i + 1], q[(i + 7) % 24])
                        if not d[i + 1].prompt.startswith("Wie"):
                            self.assertEqual(
                                d[i].prompt.split("Wie")[0], d[i + 1].prompt.split("Wie")[0]
                            )

    def test_every_label_difference_adds_exactly_one_term(self):
        run = {
            "settings": ["--contrast-prefix", "1", "4", "1"],
            "arm": "definition-normal",
            "curve": [
                {"update": 2, "targets": 96, "train_objective": 1.0, "interval_mass": 192},
                {"update": 5, "targets": 240, "train_objective": 0.5, "interval_mass": 288},
            ],
        }
        a.accounting(run)
        for key, bad in (
            ("targets", 239),
            ("interval_mass", 284),
            ("train_objective", float("nan")),
        ):
            with self.assertRaises(ValueError):
                a.accounting(
                    dict(**{**run, "curve": [run["curve"][0], {**run["curve"][1], key: bad}]})
                )
