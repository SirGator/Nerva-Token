from collections import Counter
import unittest

import dialog_instruction_case as m
import dialog_instruction_order as o


class Format(unittest.TestCase):
    def test_isolated_order(self):
        self.assertEqual(len({t.prompt for t in o.prompts()}),640)
        for group in o.variants():
            self.assertEqual(len({t.answer for t in group}),1)
            for i,j in [(0,2),(1,3),(4,5)]:
                self.assertEqual(Counter(group[i].prompt.split()),Counter(group[j].prompt.split()))

    def test_costs(self):
        rows=[dict(prompt_tokens=x) for x in [17,32,17,32,32,32]]
        o.check_costs(rows)
        for row in rows:
            row["prompt_tokens"]+=1
            with self.assertRaises(ValueError):
                o.check_costs(rows)
            row["prompt_tokens"]-=1

    def test_spelling(self):
        old={r.key:r for r in o.c.cases()}
        new=list(m.prompts())
        self.assertEqual(len({t.prompt for t in new}),480)
        for t in new:
            reference=old[t.key.rsplit("-",1)[0]]
            self.assertEqual(t.prompt.lower(),reference.prompt.lower())
            self.assertNotEqual(t.prompt,reference.prompt)
            self.assertEqual(t.answer,reference.answer)
