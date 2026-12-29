from collections import Counter
import unittest

import dialog_programs as p
import dialog_wording as task
import dialog_wording_runs as runs


class Wording(unittest.TestCase):
    def test_paired_lexicon_and_targets(self):
        a,b=[task.corpus(v) for v in task.VARIANTS]
        self.assertNotEqual(a,b)
        self.assertEqual(len(a.encode()),len(b.encode()))
        self.assertEqual(Counter(a.split()),Counter(b.split()))
        self.assertEqual([x.split("\t")[1] for x in a.splitlines()],
                         [x.split("\t")[1] for x in b.splitlines()])
        self.assertEqual([p.sha(a),p.sha(b)],[runs.HASHES[v] for v in task.VARIANTS])

    def test_all_new_forms_are_balanced(self):
        cases=list(task.fresh())
        self.assertEqual(Counter(r.op for r in cases),Counter({op:32 for op in p.OPS}))
        self.assertEqual(len({r.prompt for r in runs.prompts()}),1536)
        for r in cases:
            self.assertEqual(p.parts(r.answer),(r.name,r.op,r.n))

    def test_fixed_answers_and_reservations(self):
        for v in task.VARIANTS:
            for a,b in zip(task.samples(v),p.samples(True,width=True),strict=True):
                self.assertEqual(a.answer,b.answer)
                self.assertIn(a.name,a.prompt)
                self.assertIn(str(a.n),a.prompt)
                self.assertNotIn(a.n,p.RESERVED_NUMBERS)
                self.assertNotIn(a.name,p.NEW)
                self.assertIn("Python",a.prompt)


if __name__=="__main__":
    unittest.main()
