import unittest
from collections import Counter

import dialog_identifier_compound_crossing as v

t = v.t


class Crossing(unittest.TestCase):
    def test_same_target_in_each_row_and_balanced_within_label(self):
        for layout in t.LAYOUTS:
            crossed = Counter()
            for epoch in range(t.PERIODS):
                linked = t.practice(layout + "-linked", epoch)
                swapped = t.practice(layout + "-inverted", epoch)
                mixed = t.practice(layout + "-crossed", epoch)
                seen = Counter()
                for j, (a, b, c) in enumerate(zip(linked, swapped, mixed, strict=True)):
                    self.assertEqual(a.answer, b.answer)
                    self.assertIn(c, (a, b))
                    if t.common()[j] is not None:
                        self.assertEqual(a, b)
                        continue
                    self.assertNotEqual(a, b)
                    self.assertEqual(t.c.BASE in a.prompt, "_" in a.answer)
                    self.assertNotEqual(t.c.BASE in b.prompt, "_" in b.answer)
                    crossed[j, t.c.BASE in c.prompt] += 1
                    seen[t.c.BASE in c.prompt, "_" in c.answer] += 1
                self.assertEqual(len(seen), 4)
                self.assertEqual(set(seen.values()), {1344})
                self.assertEqual(t.ceiling(seen), 2688)
            self.assertEqual(len(crossed), t.EXERCISES * 2)
            self.assertEqual(set(crossed.values()), {2})

    def test_spelling_and_operand_are_independent(self):
        questions = v.panel("label")
        a, n = questions[0], questions[4]
        self.assertEqual(v.spelling(a, {"stop": "stop", "text": a.answer}), Counter(intact=1))
        self.assertEqual(v.spelling(a, {"stop": "length", "text": a.answer}), Counter(unparsed=1))
        self.assertEqual(
            v.spelling(a, {"stop": "stop", "text": "preis_preis + 3"})["left_twice"], 1
        )
        self.assertEqual(
            v.spelling(a, {"stop": "stop", "text": "gesamt_gesamt + 3"})["right_twice"], 1
        )
        mixed = v.spelling(n, {"stop": "stop", "text": "preis3gesamt + 7"})
        self.assertEqual(
            (mixed["use_operand"], mixed["use_separator"], mixed["only_separator"]), (1, 1, 1)
        )
        self.assertFalse(mixed["repeated"])

    def test_answers_require_both_orientations_and_both_separators(self):
        for name in t.LAYOUTS:
            items = v.panel(name)
            self.assertEqual(len({q.prompt for q in items}), len(items))
            rows = [
                {
                    "key": q.key,
                    "prompt": q.prompt,
                    "stop": "stop",
                    "text": q.answer,
                    "ids": [97 if "_" in q.answer else 51, 1],
                    "tokens": 2,
                }
                for q in items
            ]
            score = v.metrics(items, rows)
            self.assertEqual(
                (score["complete"], score["control"], score["paired"], score["separator"]),
                (192, 192, 1536, 1536),
            )
            for j in range(0, len(items), 16):
                names = [q.name for q in items[j : j + 16]]
                self.assertEqual(names[:8], names[8:])
                self.assertEqual(names[0], "_".join(reversed(names[1].split("_"))))
                for i in range(4):
                    self.assertEqual(
                        names[i], "".join("_" if c.isdigit() else c for c in names[i + 4])
                    )
            self.assertEqual(score["reason", "ok"], 1536)
            rows[1].update(text=rows[0]["text"])
            score = v.metrics(items, rows)
            self.assertEqual(score["reason", "name"], 1)
            self.assertEqual(
                [score["paired_in", f, j] for f in range(2) for j in range(2)],
                [383, 384, 384, 384],
            )
            self.assertEqual(score["both", "number"], 1536)
            self.assertEqual(score["both", "name"], 1535)
            self.assertEqual(score["reason", "ok"], 1535)
            self.assertEqual(
                (score["complete"], score["control"], score["paired"], score["separator"]),
                (191, 192, 1535, 1536),
            )
            rows[5].update(ids=[97, 1])
            score = v.metrics(items, rows)
            self.assertEqual(
                (score["complete"], score["control"], score["paired"], score["separator"]),
                (191, 191, 1535, 1535),
            )

    def test_identical_name_activation_both_ways(self):
        q = t.panel("label")[0]
        ids = {q.name: [310, 97, 343], q.answer: [310, 97, 343, 34, 45, 34, 53]}
        ids[q.prompt] = [202, 310, 97, 343, 48]
        t.check_names([q], ids)
        ids[q.prompt][2] = 51
        with self.assertRaises(ValueError):
            t.check_names([q], ids)
        ids[q.name][1] = ids[q.prompt][2] = ids[q.answer][1] = 50 + q.n
        with self.assertRaises(ValueError):
            t.check_names([q], ids)

    def test_total_guide_uses_both_controls(self):
        def values(groups, paired, shared):
            return {"shared": shared, "label": {"control": groups, "paired": paired}}

        by = {
            "label-linked": values(0, 51, 604),
            "label-crossed": values(144, 256, 547),
            "label-inverted": values(0, 64, 650),
        }
        self.assertTrue(v.evaluate(by, "label")[-1])
        by["label-linked"] = values(0, 65, 620)
        self.assertFalse(v.evaluate(by, "label")[-1])
        by["label-linked"] = values(0, 56, 651)
        self.assertFalse(v.evaluate(by, "label")[-1])
