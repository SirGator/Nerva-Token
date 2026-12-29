from pathlib import Path
from unittest import TestCase

import dialog_year_steps as steps


class QuestionRecovery(TestCase):
    def test_partial_recovery_and_turnover_can_preserve_the_total(self):
        before = {"a", "b", "c", "d"}
        after = {"c", "d", "e", "f"}
        treated = {"a", "c", "e", "g"}
        self.assertEqual(steps.recovery(before, after, treated), (1, 1, 1, 1))
        self.assertEqual(steps.recovery(before, after, after), (0, 2, 2, 0))
        self.assertEqual(steps.recovery(before, after, before), (2, 2, 0, 0))

    def test_archived_short_questions(self):
        root = Path(__file__).resolve().parents[1] / "dialog-year-copy" / "interventions"
        prior = steps.e.read(root / "steps.json.gz")
        last = steps.e.read(root / "last.json.gz")
        self.assertEqual(prior["panel"], steps.e.fingerprint())
        self.assertEqual(last["panel"], prior["panel"])
        before = steps.question_hits(prior["runs"]["5279"]["records"])
        hits = {m: steps.question_hits(r["records"]) for m, r in last["runs"].items()}
        after = hits["000"]
        self.assertEqual((len(before), len(after), len(before - after)), (116, 13, 108))
        self.assertEqual(steps.recovery(before, after, hits["100"]), (75, 6, 3, 52))
        self.assertEqual(steps.recovery(before, after, hits["111"]), (69, 3, 0, 13))
        for treated in hits.values():
            self.assertEqual(sum(steps.recovery(before, after, treated)), len(treated))
