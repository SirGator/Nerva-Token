import unittest

import dialog_identifier_compound_cues as t


class TestCues(unittest.TestCase):
    def test_only_verb_phrase_and_name_separator_change(self):
        cases = t.cases()
        self.assertEqual(len(cases), 7680)
        self.assertEqual(len({q.prompt for q in cases}), 7680)
        base = t.x.cases()[:768]
        for j, q in enumerate(cases):
            cue = list(t.CUES)[j // 1536]
            orig = base[j % 768]
            self.assertEqual(
                q.prompt.replace(t.CUES[cue], t.BASE).replace(q.name, orig.name), orig.prompt
            )
            self.assertEqual((q.n, q.op), (orig.n, orig.op))
            self.assertTrue(q.name.isidentifier())
            if j // 768 % 2:
                self.assertNotIn(str(orig.n), q.name)
                self.assertEqual(q.name.replace("2", "_").replace("3", "_"), orig.name)
            else:
                self.assertEqual(q.answer, orig.answer)

    def test_exposure_is_about_ids(self):
        for kind in ("terminal", "late"):
            rows = t.x.samples(kind)
            self.assertEqual(sum(q.prompt.count(t.BASE) for q in rows), 2688)
            self.assertTrue(
                all(
                    q.prompt.count(t.BASE) == q.prompt.count("_") == q.answer.count("_")
                    for q in rows
                )
            )
            self.assertTrue(any("ß" in q.prompt and t.BASE not in q.prompt for q in rows))
        self.assertEqual(bytes.fromhex(t.s.vocabulary()[326]), "ß".encode())
        self.assertEqual(bytes.fromhex(t.s.vocabulary()[97]), b"_")

    def test_strict_grading_for_digit_names(self):
        items = t.cases()
        questions = [items[0], items[768]]
        results = [
            {"key": q.key, "prompt": q.prompt, "text": q.answer, "stop": "stop", "tokens": 8}
            for q in questions
        ]
        self.assertEqual(t.score(questions, results)[1], [True, True])
        self.assertEqual(
            t.score(questions[:1], results[:1])[1], t.x.score(questions[:1], results[:1])[1]
        )
        results[1]["text"] = items[0].answer
        self.assertEqual(t.score(questions, results)[1], [True, False])
