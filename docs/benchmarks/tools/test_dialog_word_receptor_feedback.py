import unittest

import dialog_word_receptor_blocks as m
import dialog_word_receptor_feedback as x


class ContactControl(unittest.TestCase):
    def test_only_contact_budget_changes(self):
        for mode in x.PREP:
            prefix = f"within-negative-{mode}-f"
            groups, rows, opts = x.design(16530, prefix + "0")
            for n in (1, 16):
                g, t, c = x.design(16530, prefix + str(n))
                self.assertEqual((g, t), (groups, rows))
                self.assertEqual(c, opts + ["--input-feedback", str(n)])
                self.assertGreaterEqual(384 - 11 * n, 11 * n)
            offsets, lead = m.conditions(mode)
            self.assertEqual(
                [a + len(lead) for a in offsets], [i + x.p.PREP[mode][0] for i in m.TIMES]
            )

    def test_unmatched_schedules_or_resource_changes_rejected(self):
        data = {"runs": [{"seed": s, "arm": k} for s in x.t.SEEDS for k in x.ARMS]}
        self.assertEqual(len(m.subset(data)), 180)
        data["runs"][0], data["runs"][1] = data["runs"][1], data["runs"][0]
        with self.assertRaises(ValueError):
            m.subset(data)
        item = {
            "seed": 16530,
            "arm": "within-negative-cue-f1",
            "train": "rows",
            "plan": "plan",
            "curve": [{"neurons": "54", "edges": "946"}],
        }
        with self.assertRaises(ValueError):
            x.controls({"runs": [item]}, {"runs": []}, {"runs": []})
        item["curve"][0]["edges"] = "945"
        with self.assertRaises(ValueError):
            x.controls(
                {"runs": [item, dict(item, arm="within-negative-cue-f4", train="changed")]},
                {"runs": []},
                {"runs": []},
            )
