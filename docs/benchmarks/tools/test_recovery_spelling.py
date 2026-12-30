"""An apparently perfect rule score can be obtained without reading the whole name."""
from dataclasses import replace
from unittest import TestCase

from recovery.assignment_study import Block
from recovery.confirmation import PLAN
from recovery.spelling import EXPECTED, calibrate, check_switch, questions, relation, score
from recovery.tasks import WORLDS
from recovery_spelling import arms, origin
from recovery_spelling_results import report, summary


class SpellingTests(TestCase):
    def worlds(self):
        for plan, start in ((PLAN,18440), (Block(18704).plan,18704)):
            for seed in range(start,start+4):
                yield {m:plan.world(seed,m) for m in WORLDS}

    def test_interpreter_and_unseen_pairs(self):
        for worlds in self.worlds():
            w = worlds["12"]
            excluded = {p for d in ("A","B") for split in
                        ("train","test","valid","novel-test","novel-valid","practice")
                        for p in w.pairs(d,split)}
            qs = questions(w,"regular")
            self.assertEqual(len(qs), 2048)
            self.assertTrue(all((q.left,q.right) not in excluded for q in qs))
            self.assertEqual({q.prompt for q in qs} & {q.prompt for q in questions(w,"mixed")},set())
            for q in qs:
                self.assertEqual(w.solve(q.prompt,"A"),q.answer)
                self.assertNotEqual(worlds["21"].solve(q.prompt,"A"),q.answer)
            # The alias is fixed across all choices, the two ordered displays and both worlds.
            aliases = {}
            for q in qs[1::2]:
                nick = q.prompt[-3:-1] if hasattr(w,"syntax") else q.prompt[-2:]
                pair = frozenset((q.left,q.right))
                self.assertEqual(aliases.setdefault(pair,nick),nick)
                self.assertTrue(set(nick).isdisjoint(q.left+q.right))
            self.assertEqual(len(aliases),64)

    def test_exact_shortcut_limits(self):
        for worlds in self.worlds():
            for dataset in EXPECTED:
                outcomes = calibrate(worlds,dataset)
                for metric in ("first","last"):
                    for kind,t in outcomes[metric].items():
                        self.assertEqual(t["all"]["items"],896 if dataset=="within" else 1984)
                        if dataset!="within":
                            self.assertEqual(t[metric]["complete"],0)
                            self.assertEqual(t[metric]["items"],192)
                            self.assertEqual(t["all"]["complete"],112)

    def test_letter_changes_are_exact(self):
        w = PLAN.world(18440,"12")
        a,c,b,d = questions(w,"regular")[4:8]
        self.assertEqual((a.prompt,b.prompt),("FGM|FBN?FG","FGM|FBN?FB"))
        self.assertEqual(relation(a.left,a.right),"first")
        check_switch(a,b)
        check_switch(c,d)
        for q in (a, replace(b,prompt=b.prompt+"|"), replace(b,answer=a.answer),
                  replace(b,prompt=b.prompt.replace("M","N"))):
            with self.assertRaises(ValueError):
                check_switch(a,q)

    def test_wrong_stop_preserves_digit_flip_but_loses_one_switch(self):
        worlds = next(self.worlds())
        raw = {m:[q.answer for q in questions(w,"regular")] for m,w in worlds.items()}
        raw["12"][4] = "11"
        stats = score(worlds,"regular",raw)["rule"]["first"]
        self.assertEqual((stats["items"], stats["complete"]), (255,15))
        self.assertEqual((stats["switch"], stats["changed"], stats["both"]), (63,64,31))
        for bad in (raw["12"][:-1], ["1"]+raw["12"][1:]):
            with self.assertRaises(ValueError):
                score(worlds,"regular",{**raw,"12":bad})

    def test_sources_for_untaught_controls(self):
        self.assertEqual(origin("C0"),("A",0))
        self.assertEqual(origin("onlyB",mixed=True),("onlyB-early-unseen",0))
        self.assertEqual(origin("priorB"),("priorB",-1))
        self.assertEqual(len(arms(False)),14)
        self.assertEqual(len(arms(True)),13)
        self.assertNotIn("delayed",arms(True))
        self.assertNotIn("AB16",arms(False))

    def test_paired_contrast_does_not_pool_the_two_letters(self):
        baseline = calibrate(next(self.worlds()),"regular")
        x = baseline["first"]["rule"]
        y = baseline["last"]["rule"]
        result = summary({3:x,2:x,9:y}, "regular")
        self.assertEqual(result["pass_first"]["positive"],1)
        self.assertEqual(result["pass_last"]["positive"],2)
        self.assertEqual(result["pass_both"]["mean"],0.)
        self.assertEqual(result["first_minus_last"]["mean"],-1/3)
        self.assertEqual(result["all"]["items"]["mean"],.96875)
        with self.assertRaises(ValueError):
            list(report({},False))
