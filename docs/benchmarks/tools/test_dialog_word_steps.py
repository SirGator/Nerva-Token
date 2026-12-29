from collections import Counter
from itertools import chain
import unittest

import dialog_role_pauses as timing
import dialog_roles as r
import dialog_word_steps as w


class LearningStages(unittest.TestCase):
    def test_all_assigned_contexts_are_independent(self):
        for seed in w.SEEDS:
            panel=w.panel(seed)
            keys=[q.prompt for q in w.tasks(seed)]
            self.assertEqual(len(keys),len(set(keys)))
            self.assertEqual(len(keys),4488)
            for phase in ("train","novel"):
                for g in panel["bind",phase]:
                    self.assertEqual(len(g),8)
                    self.assertEqual(Counter(q.prompt[2]+q.prompt[6] for q in g),
                                     Counter({"11":2,"12":2,"21":2,"22":2}))
                    self.assertEqual(Counter(q.answer for q in g),Counter({"1.":4,"2.":4}))
                    self.assertEqual(sum(q.prompt[6]+"."==q.answer for q in g),6)
                    self.assertEqual(sum(q.prompt[2]+"."==q.answer for q in g),6)

    def test_paired_updates_and_holdout(self):
        for seed in (16530,16531):
            a,b=(w.curriculum(seed,arm) for arm in ("ordered","mixed"))
            self.assertEqual(Counter(a),Counter(b))
            self.assertNotEqual(a,b)
            text,plan=w.prepare(a,5)
            self.assertEqual(len(plan.splitlines()),5)
            for name in r.orientations(w.check.rename(r.HELD,seed)):
                self.assertNotIn(name,text)
            cases=list(chain.from_iterable(a))
            self.assertEqual((len(cases),sum(q.limit for q in cases)),(36720,88128))
            self.assertEqual([len(s) for s in a],[24]*1530)

    def test_completion_and_identification_are_separate(self):
        group=[[w.Case("A?","A."),w.Case("B?","B.")]]
        scored=w.score(group,{"A?":"AA","B?":"B."})
        self.assertEqual((scored["first"],scored["word"],scored["end"],
                          scored["exact"],scored["complete"]),(2,2,1,1,0))
        prompts=[w.Case("AB?","AB.")]
        data={"questions":w.sha("AB?\t3\n"),"outputs":"BA."}
        self.assertEqual(w.decode(data,prompts),{"AB?":"BA."})
        for bad in ["AB","ABCD","ABC!","AZ."]:
            with self.assertRaises(AssertionError):
                w.decode(dict(data,outputs=bad),prompts)

    def test_all_durations_must_work_on_the_same_pair(self):
        table={}
        for q in ("AB","BA","CD","DC"):
            for i in range(2):
                table[q+str(i+1)]=[float(x==q[i]) for x in r.SYMBOLS]
        pairs=("AB","CD")
        self.assertEqual(timing.completed([table]*3,pairs),2)
        d1=dict(table,AB1=[1.]*8)
        d2=dict(table,DC2=[0.]*8)
        self.assertEqual(timing.completed([d1,table,d2],pairs),0)
        self.assertEqual(timing.completed([table,d1,table],pairs),1)
