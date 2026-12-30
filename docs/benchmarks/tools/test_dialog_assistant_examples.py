import json
import unittest
from collections import Counter

import assistant_cases
import dialog_assistant_examples as t
import dialog_programs as programs


class JointExamples(unittest.TestCase):
    def test_exact_panels_and_no_assistant_question(self):
        train, dev = t.training(), t.panel()
        self.assertEqual(
            t.digest(train), "375d4ceb01446f6f4ae7182903659d010a63488a1d7860537423d095a028941b"
        )
        self.assertEqual(
            t.digest(dev), "156c83eb234af4ce9346e3ffb71b597fa29d191aac551180a0962245fd0ee3fc"
        )
        self.assertEqual(len({x.key for x in train + dev}), 14112)
        self.assertTrue(
            {x.prompt for x in train + dev}.isdisjoint(x.prompt for x in assistant_cases.CASES)
        )
        self.assertEqual(Counter(x.task for x in train), {task: 1536 for task in t.TASKS})
        for i in range(768):
            self.assertEqual(dev[i].answer, dev[768 + i].answer)
            self.assertNotEqual(dev[i].prompt, dev[768 + i].prompt)
        for word in t.NEW:
            self.assertTrue(all(word not in x.prompt + x.answer for x in train))

    def test_opposite_directions_are_held_together(self):
        for source in (t.pairs, t.bindings):
            train, dev = source(False), source(True)
            self.assertTrue(set(dev).isdisjoint(train))
            self.assertEqual((len(train), len(dev)), (96 if source is t.pairs else 48, 24))
        self.assertEqual(Counter(i for p in t.pairs(True) for i in p), {i: 3 for i in range(16)})
        for task in ("word", "change", "python"):
            self.assertEqual(set(Counter(r.answer for r in t.cases(task, "pair")).values()), {6})
        for task in ("order", "evidence"):
            for split in ("train", *t.HELD):
                examples = list(t.cases(task, split))
                for i in range(0, len(examples), 4):
                    labels = Counter(q.answer for q in examples[i : i + 4])
                    self.assertEqual(sorted(labels.values()), [2, 2])
                    self.assertIn("unbekannt" if task == "evidence" else "ja", labels)

    def test_no_practiced_structured_answer_on_held_bindings(self):
        self.assertEqual(t.VARIABLES, programs.NAMES)
        for task in ("json", "expression", "identifier"):
            answers = {r.answer for r in t.cases(task)}
            new = list(t.cases(task, "pair"))
            self.assertEqual(len({r.answer for r in new}), 96)
            self.assertTrue(answers.isdisjoint(r.answer for r in new))
            if task == "json":
                self.assertEqual(
                    Counter(type(json.loads(r.answer)) for r in new), {dict: 48, list: 48}
                )
            else:
                self.assertEqual(
                    Counter(programs.parts(r.answer)[1] for r in new), {op: 12 for op in t.OPS}
                )

    def test_examples_are_only_legal_in_defined_conditions(self):
        for names in (("order", "new"), ("count", "train"), ("word", "dev")):
            with self.assertRaises(ValueError):
                list(t.cases(*names))
        self.assertEqual(t.select("Zaluko", "Haus", 0, 2)[1], "Zaluko")
        self.assertEqual(t.change("Zaluko", "Rinoko", 1, 3)[1], "Rinoko")
        self.assertEqual(t.evidence("Zaluko", "Haus", 1, 1, 7)[1], "unbekannt")
        self.assertEqual(t.evidence("Zaluko", "Haus", 0, 1, 7)[1], "7")
