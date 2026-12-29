import unittest
from collections import Counter

import dialog_identifier_distance as p
import dialog_spelling as d


class SpellingTest(unittest.TestCase):
    def test_exactly_matched_lesson_frequencies(self):
        for arm in d.ARMS:
            lessons = d.lessons(arm)
            self.assertEqual(len(lessons), 18)
            rows = Counter(i for epoch in lessons for a, b in epoch for i in range(a, b))
            self.assertEqual(len(rows), 13440)
            self.assertTrue(all(rows[i] == (6 if i < 8064 else 18) for i in range(13440)))
            self.assertTrue(all(sum(b - a for a, b in e) % 32 == 0 for e in lessons))
        self.assertEqual(len(d.probes()), 1632)
        self.assertEqual(len({q.prompt for q in d.probes()[:608]}), 608)
        self.assertEqual(len(d.corpus().splitlines()), 13440)

    def test_prefix_and_exact_spelling_are_separate(self):
        q = d.probes()[0]
        record = {
            "key": q.key,
            "prompt": q.prompt,
            "text": q.prompt + " + 2",
            "tokens": 6,
            "stop": "stop",
        }
        self.assertEqual(d.copies([q], [record]), (1, 0, [False]))
        record.update(text=q.prompt, stop="length")
        self.assertEqual(d.copies([q], [record]), (1, 0, [False]))
        record.update(stop="stop")
        self.assertEqual(d.copies([q], [record]), (1, 1, [True]))
        record.update(prompt="bad")
        with self.assertRaises(ValueError):
            d.copies([q], [record])

    def test_both_orders_agree_except_name(self):
        for panel in [d.commands(), p.questions()]:
            for a, b in zip(panel[::2], panel[1::2], strict=True):
                self.assertEqual((a.op, a.n), (b.op, b.n))
                self.assertEqual(a.name, b.name[::-1])
                self.assertNotEqual(a.name, b.name)
                self.assertNotEqual(a.prompt, b.prompt)
                self.assertNotEqual(a.answer, b.answer)

    def test_complete_reversals_require_every_operator(self):
        questions = list(p.base.task.panel())
        scores = [{"correct": 1} for _ in questions]
        self.assertEqual(p.by_name(questions, scores), (64, 32, 0))
        scores[0]["correct"] = 0
        self.assertEqual(p.by_name(questions, scores), (63, 31, 0))
        for i in range(0, 16, 2):
            scores[i]["correct"] = 0
        self.assertEqual(p.by_name(questions, scores), (63, 31, 1))
        with self.assertRaises(ValueError):
            p.by_name(questions[:-1], scores[:-1])

    def test_distance_graph_timing(self):
        old = p.lex.recipe(16464, 2)
        self.assertEqual(p.recipe(16464), old)
        self.assertEqual(p.recipe(16464, 1, 2), old[:5] + [1] + old[6:] + ["--response-wait", 2])
        self.assertNotEqual(p.recipe(16464, 2, 0, "both"), old)
        with self.assertRaises(ValueError):
            p.recipe(16464, 2, -1)

    def test_sentence_swap_and_terminal_period(self):
        for q in d.base.task.panel():
            a, b, c, z = [p.render(q, k) for k in ("early", "middle", "late", "terminal")]
            for x in (a, b, c, z):
                self.assertEqual(x.answer, q.answer)
            self.assertEqual(Counter(a.prompt), Counter(b.prompt))
            self.assertEqual(Counter(b.prompt), Counter(c.prompt))
            self.assertEqual(c.prompt, z.prompt + ".")
            self.assertTrue(z.prompt.endswith(z.name))

    def test_name_and_answer_holdouts_in_all_conditions(self):
        for k in p.ARMS:
            text = p.corpus(k)
            self.assertEqual(len(text.splitlines()), 8064)
            self.assertEqual(
                {q.name for q in p.samples(k) if len(q.name) == 2}, set(d.base.task.names("pair"))
            )
            self.assertEqual(
                sum(
                    r.prompt.endswith("Die Variable heißt " + r.name + ".")
                    for r in p.samples(k)
                    if len(r.name) == 2
                ),
                2688 if k == "late" else 0,
            )
