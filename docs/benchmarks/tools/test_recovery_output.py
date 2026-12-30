"""An interaction of all three factors is distinct from paired output accuracy."""
from itertools import product
from unittest import TestCase

from recovery.assignment_study import Block
from recovery.confirmation import PLAN
from recovery.output import (SIGNS, aligned, compare, prompts, summarize)
from recovery.tasks import WORLDS
from recovery_output import report


def artificial(function, *, stop="."):
    digits,raw = {},{}
    for w,m in zip((1,-1),WORLDS,strict=True):
        logits = [(function(w,c,q),0.) for c,q in product((1,-1),repeat=2)]
        digits[m] = logits
        raw[m] = [("1" if a>=b else "2")+stop for a,b in logits]
    return compare(digits,raw)


class TestOutput(TestCase):
    def test_removes_every_lower_order_term(self):
        for i,j,k in product(range(2),repeat=3):
            result = artificial(lambda w,c,q:w**i*c**j*q**k)
            self.assertEqual(result["contrast"],int(i==j==k==1))
            self.assertEqual(result["consistent"],i==j==k==1)
        mixed = artificial(lambda w,c,q:2*w*c*q+4*w*q-8*c*q+16*w+32*q-64*w*c+128*c-256)
        self.assertEqual(mixed["contrast"],2.)
        self.assertFalse(mixed["consistent"])

    def test_correct_directions_do_not_guarantee_native_answers(self):
        weak = artificial(lambda w,c,q:3+w*c*q)
        self.assertTrue(weak["consistent"])
        self.assertFalse(weak["preferred"])
        self.assertFalse(weak["first"])
        strong = artificial(lambda w,c,q:w*c*q/4,stop="2")
        self.assertTrue(strong["preferred"])
        self.assertTrue(strong["over01"])
        self.assertFalse(strong["over05"])
        self.assertTrue(strong["first"])
        self.assertFalse(strong["complete"])
        self.assertEqual(strong["differences"],[s*.5 for s in SIGNS])

    def test_unmatched_and_invalid_scores(self):
        logits = {m:[(1.,0.)]*4 for m in WORLDS}
        raw = {m:["1."]*4 for m in WORLDS}
        self.assertFalse(compare(logits,raw)["consistent"])
        for bad in ([(float("nan"),1)]*4, [(1.,0.)]*3, [(0.,1.)]*4):
            with self.assertRaises(ValueError):
                compare({**logits,"12":bad},raw)
        with self.assertRaises(ValueError):
            list(report({}, False))

    def test_balanced_pairs_and_conditional_denominators(self):
        for plan,seed in ((PLAN,18440),(Block(18704).plan,18704)):
            worlds = {m:plan.world(seed,m) for m in WORLDS}
            cases = {m:prompts(w) for m,w in worlds.items()}
            self.assertEqual(len(cases["12"]),736)
            raw = {m:[q.answer for q in qs] for m,qs in cases.items()}
            obs = {m:dict(digit_logits=[(float(v=="1."),float(v=="2.")) for v in values])
                   for m,values in raw.items()}
            baseline = aligned(worlds,obs,raw)
            self.assertTrue(all(t["complete"] and t["contrast"]==1 for t in baseline.values()))
            raw["21"][0] = raw["21"][0][0]+"1"
            changed = aligned(worlds,obs,raw)
            result = summarize({"A":baseline,"AB":changed})
            self.assertEqual(result["regular"]["all"]["n"],128)
            self.assertEqual(result["first"]["all"]["n"],16)
            section = result["within"]["lost"]
            self.assertEqual(section["n"],1)
            self.assertEqual(section["stages"]["AB"]["first"],1.)
            self.assertEqual(section["stages"]["AB"]["complete"],0.)
            self.assertIsNone(result["last"]["lost"]["stages"]["A"]["contrast"])
            with self.assertRaises(ValueError):
                aligned({m:worlds["12"] for m in WORLDS},obs,raw)
