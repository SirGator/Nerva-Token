import unittest
from copy import deepcopy

import dialog_assistant_practice as a

t = a.lex


class Vocabulary(unittest.TestCase):
    def setUp(self):
        self.ports = a.expected_ports()

    def test_change_in_count_and_in_id_fail(self):
        sweep = t.b.read(a.VOCAB)
        self.assertEqual([r["merges"] for r in sweep["plans"]], list(t.SIZES))
        for plan in sweep["plans"]:
            old = t.verify_entry(plan)
            self.assertEqual(old[0].prompt, 12544)
        bad = deepcopy(sweep["plans"][0])
        bad["table"][8][0] += 1
        with self.assertRaises(ValueError):
            t.verify_entry(bad)
        bad["table"][8][2] = "ff"
        with self.assertRaises(ValueError):
            t.verify_entry(bad)

    def test_no_missing_letters_for_novel_names(self):
        questions = t.b.t.panel()[1536:]
        counts = t.spellable(self.ports, questions)
        for task in ("word", "change", "evidence"):
            self.assertEqual(counts[task]["reachable"], 96)
        self.assertEqual(counts["word"]["atomic"], 0)
        self.assertEqual(counts["change"]["atomic"], 0)
        self.assertEqual(counts["evidence"]["atomic"], 96)

    def test_counting_uses_frozen_neuron_ids_and_end_event(self):
        state = t.summarise(self.ports)
        self.assertEqual((state["ports"], state["inputs"], state["outputs"]), (642, 470, 280))
        self.assertEqual((state["transitions"], state["answers"]), (386592, 58183))
        self.assertEqual((state["initial_cells"], state["initial_edges"]), (1476, 58410))
        row = {"ids": [ord("A") + 2, 1], "text": "A", "stop": "stop", "tokens": 2}
        t.verify_answer(row, self.ports, 2)
        t.verify_answer(
            {"ids": [257, 1], "text": "\ufffd", "stop": "invalid", "tokens": 2, "raw_hex": "ff"},
            self.ports,
            4,
        )
        t.verify_answer(
            {"ids": [0], "text": "", "stop": "invalid", "tokens": 1, "raw_hex": ""}, self.ports, 4
        )
        for bad in (
            {"ids": [67, 67]},
            {"stop": "invalid"},
            {"tokens": 3},
            {"ids": [1, 1]},
            {"text": "B"},
            {"ids": [642, 1]},
        ):
            with self.assertRaises(ValueError):
                t.verify_answer({**row, **bad}, self.ports, 8)
