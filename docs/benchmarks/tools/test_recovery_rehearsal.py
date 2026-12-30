from copy import deepcopy
from unittest import TestCase

from recovery.confirmation import TARGETS
from recovery_rehearsal import ARMS, fractions, record, report


def mock_start(*, acquired, distributed, blocked):
    def counts(full):
        return {key: [16 if full else 15, 16, int(full), 1] for key in TARGETS}

    def change(full):
        items = dict(before=16, after=15+int(full), total=16, retained=15+int(full),
                     rate=(15+int(full))/16)
        groups = dict(before=1, after=int(full), total=1, retained=int(full), rate=int(full))
        return {key:dict(items=items.copy(), groups=groups.copy()) for key in TARGETS}

    end = dict(zip(ARMS, (False, distributed, blocked), strict=True))
    return dict(tests=dict(A=counts(True), **{arm:counts(ok) for arm,ok in end.items()}),
                after={arm:change(ok) for arm,ok in end.items()},
                b_tests={arm:counts(True) for arm in end}, b_learn={arm:True for arm in end},
                eligible=dict(acquired=acquired, transfer=False, learned_b=True),
                d1=dict(items=0))


class RehearsalTests(TestCase):
    def setUp(self):
        self.row = mock_start(acquired=True, distributed=True, blocked=False)

    def test_pairing_and_acquisition(self):
        other = mock_start(acquired=False, distributed=False, blocked=True)
        tables = list(report({4:self.row, 5:other}))
        metric = next(t for t in tables if t["metric"] == "A/new-rule/groups")
        delta = metric["contrast"]["refresh-minus-refreshBlock"]
        self.assertEqual((delta["n"], delta["mean"], delta["positive"], delta["negative"]),
                         (2, 0, 1, 1))
        joint = next(t for t in tables if t.get("second") == "refreshBlock")
        self.assertEqual((joint["n"], joint["difference"]["mean"]), (1, 1))
        self.assertEqual(joint["outcomes"], {"00":0, "01":0, "10":1, "11":0})

    def test_joint_success_requires_b(self):
        self.row["b_learn"]["refresh"] = False
        rec = record(self.row,"refresh")
        self.assertEqual((rec["transfer"], rec["both"]), (1,0))

    def test_no_full_initial_groups_preserves_accuracy_but_leaves_retention_missing(self):
        r = self.row
        r["tests"]["A"]["rule"] = [15,16,0,1]
        r["after"]["refresh"]["rule"]["items"].update(before=15,retained=15)
        r["after"]["refresh"]["rule"]["groups"].update(before=0,retained=0,rate=None)
        rec = record(r,"refresh")
        self.assertEqual(rec["A/rule/groups"], 1)
        self.assertIsNone(rec["retained/rule/groups"])
        self.assertIsNone(rec["rule_minus_fact/groups"])

    def test_disagreeing_totals_are_rejected(self):
        for bad in ([16,16,0,1], [15,16,1,1], [8,8,0,1], [0,0,0,0]):
            with self.assertRaises(ValueError):
                fractions(bad)
        for key in ("before","after","total","retained","rate"):
            bad = deepcopy(self.row)
            bad["after"]["AB"]["fact"]["items"][key] = 0
            with self.assertRaises(ValueError):
                record(bad, "AB")
        self.row["eligible"]["transfer"] = True
        with self.assertRaises(ValueError):
            record(self.row,"AB")
