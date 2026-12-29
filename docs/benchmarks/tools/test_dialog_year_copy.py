from collections import Counter
import unittest

import dialog_year_copy as copy


class TestYearCopy(unittest.TestCase):
    def test_slow_state_only_extends_existing_recipe(self):
        base=copy.recipe("mixed",16461,48)
        self.assertNotIn("--slow-state",base)
        for state in ([.95,.05,.75],[.95,.05,-.75]):
            self.assertEqual(copy.recipe("mixed",16461,48,state),base+["--slow-state",*state])
        for bad in ([1.2,.01,-1.],[-.1,1.,1.],[.99,float("nan"),1.],[.9,1.]):
            with self.assertRaises(ValueError):
                copy.recipe("mixed",16461,48,bad)

    def test_late_drift_keeps_initial_recipe_and_excludes_simultaneous_limits(self):
        state = [.95,.05,.75]
        initial = copy.recipe("mixed",16461,48,state)
        self.assertEqual(copy.recipe("mixed",16461,48,state,fine_drift=.02),
                         initial+["--fine-slow-drift",.02])
        for setting in (dict(slow=None), dict(slow=state,drift=.01), dict(slow=[1.,.05,.75])):
            with self.assertRaises(ValueError):
                copy.recipe("mixed",16461,48,fine_drift=.02,**setting)

    def test_strict_holdout(self):
        cases=list(copy.panel())
        self.assertEqual(len({c.key for c in cases}),2200)
        self.assertEqual(len({c.prompt for c in cases}),2200)
        held={c.year for c in cases if c.group=="unseen"}
        seen={c.year for c in cases if c.group=="seen"}
        self.assertEqual(len(held),220)
        self.assertEqual(len(seen),220)
        self.assertEqual(set(Counter(y[:3] for y in held).values()),{2})
        for v,h in copy.HASHES.items():
            data=list(copy.examples(v))
            self.assertEqual(len(data),3520)
            self.assertEqual(copy.years.data.sha(copy.corpus(v)),h)
            trained={c.year for c in data}
            self.assertEqual(len(trained),880)
            self.assertTrue(trained.isdisjoint(held))
            self.assertTrue(seen<=trained)
            for c in data+cases:
                self.assertEqual(copy.years.YEAR.findall(c.prompt),[c.year])

    def test_lessons_change_only_when_an_example_is_presented(self):
        cases=list(copy.examples("mixed"))
        for order,frames in [("short",copy.TRAIN[:2]),("delayed",copy.TRAIN[2:])]:
            plan=copy.schedule("mixed",order,48)
            self.assertEqual(len(plan),48)
            counts=Counter()
            for epoch,spans in enumerate(plan):
                ids=[i for a,b in spans for i in range(a,b)]
                self.assertEqual(len(ids),len(cases))
                if epoch<12:
                    self.assertEqual({cases[i].frame for i in ids},set(frames))
                if epoch>=24:
                    self.assertEqual(ids,list(range(len(cases))))
                counts.update(ids)
            self.assertEqual(counts,Counter({i:48 for i in range(len(cases))}))
            self.assertEqual(len(copy.audit.lesson_text(plan,len(cases)).splitlines()),48)
        self.assertIsNone(copy.schedule("mixed","mixed",16))
        with self.assertRaises(ValueError):
            copy.schedule("end","short",48)
        for plan in [[],[[]],[[(1,5)]],[[(0,7)]],[[(0,3),(4,2)]]]:
            with self.assertRaises(ValueError):
                copy.audit.lesson_text(plan,5)

    def test_slow_budget_is_explicit(self):
        slow=[0.99,-0.5,0.2]
        before=copy.recipe("mixed",16461,48,slow)
        self.assertEqual(copy.recipe("mixed",16461,48,slow,0.02),before+["--slow-drift",0.02])
        self.assertEqual(copy.recipe("mixed",16461,48,slow,None,0.02),
                         before+["--fine-slow-drift",0.02])
        with self.assertRaises(ValueError):
            copy.recipe("mixed",16461,48,slow,0.01,0.02)
        for state,d in [(slow,-0.1),(slow,float("nan")),([1,0,1],1),(None,0.1)]:
            with self.assertRaises(ValueError):
                copy.recipe("mixed",16461,48,state,d)
            with self.assertRaises(ValueError):
                copy.recipe("mixed",16461,48,state,None,d)

    def test_end_and_answer_are_separate(self):
        c=copy.Case("unseen","end","1950")
        def g(text,stop="stop"):
            return copy.grade(c,dict(key=c.key,prompt=c.prompt,stop=stop,
                                     tokens=5,prompt_tokens=10,text=text))
        self.assertEqual(g("1950")["exact"],1)
        self.assertEqual(g("1950","length")["exact"],0)
        self.assertEqual(g("1950","length")["d4"],1)
        self.assertEqual(g("1950\n")["exact"],0)
        self.assertEqual(g("195")["valid"],0)
        self.assertEqual(g("1951")["d4"],0)
        self.assertEqual(g("1951")["valid"],1)
        self.assertEqual(g("1951")["exact"],0)
        with self.assertRaises(ValueError):
            g("1950","unknown")


if __name__=="__main__":
    unittest.main()
