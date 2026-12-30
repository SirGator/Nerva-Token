import unittest

import dialog_assistant_reading_steps as d
from dialog_coverage import Port


class ReadingStepsTest(unittest.TestCase):
    def setUp(self):
        self.ports = [Port(0, 0, b""), Port(0, 1, b""), Port(1, 1, b"A"), Port(2, 0, b"B")]
        self.item = d.b.t.Case("read-3", "read", "Welche Folge?", "AB")
        self.answer = [(2, 2, 1, 1.0, 0.0), (3, 2, 2, 1.5, 1.0), (1, 1, 1, 0.4, 0.0)]
        self.anchor = {
            "key": self.item.key,
            "text": "AAA",
            "prompt_sha256": d.b.sha(self.item.prompt),
            "stop": "stop",
            "ids": [2, 2, 2, 1],
            "tokens": 4,
            "prompt_tokens": 9,
        }

    def test_compare_free_until_first_error(self):
        # The third decision legitimately differs as the teacher has now supplied B.
        self.assertEqual(
            d.validate(9, self.answer, self.item, self.ports, self.anchor), (9, (2, 3, 1))
        )
        self.assertRaises(
            ValueError, d.validate, 8, self.answer, self.item, self.ports, self.anchor
        )
        self.anchor.update(text="ABA", ids=[2, 3, 2, 1])
        self.assertRaises(
            ValueError, d.validate, 9, self.answer, self.item, self.ports, self.anchor
        )

    def test_verify_ports_and_metrics(self):
        v = d.metrics([self.answer], self.ports)
        self.assertEqual(
            [v[k] for k in ("body_n", "body", "first", "more", "stop", "covered", "same")],
            [2, 1, 1, 0, 1, 0, 0],
        )
        self.assertEqual(v["more_loss"], 1.5)
        for t, top, rank in ((2, 2, 1), (3, 4, 1), (3, 2, 0)):
            seq = self.answer.copy()
            seq[1] = (t, top, rank, 1.0, 1.0)
            self.assertRaises(ValueError, d.validate, 9, seq, self.item, self.ports)

    def test_no_answer_leaks_into_original_prompt(self):
        lines = d.request(((self.item,), ())).splitlines()
        self.assertEqual([a.split("\t")[0] for a in lines], list(d.MODES))
        for line in lines:
            _, p, a = line.split("\t")
            self.assertEqual(
                (bytes.fromhex(p).decode(), bytes.fromhex(a).decode()), (self.item.prompt, "AB")
            )


if __name__ == "__main__":
    unittest.main()
