from dataclasses import replace
import unittest

import german_years as y
import german_year_train as training


class GermanYears(unittest.TestCase):
    def setUp(self):
        self.item=y.Item("year-id","Eröffnung 1981.\nUmbau 1999.","Wann war der Umbau?", "1999")

    def grade(self, ans, stop="stop", **new):
        row=dict(key=self.item.key,prompt=self.item.case().prompt,stop=stop,
                 prompt_tokens=41,tokens=5,text=ans)
        return y.grade(self.item,dict(row,**new),"1999")

    def test_random_reassignment_retains_failures_and_ignores_duplicate_mentions(self):
        items=[self.item,replace(self.item,context="1999 und 1999."),self.item,self.item]
        trials=[dict(text=" 1999 ",stop="stop"),dict(text="1981",stop="stop"),
                dict(text="1999",stop="length"),dict(text="?",stop="stop")]
        self.assertEqual(y.reassigned(items,trials),(2,1.75,1.0))
        with self.assertRaises(ValueError):
            y.reassigned(items,trials[:-1])

    def test_position_repetition_is_independent_of_year_validity(self):
        self.assertEqual(y.repetitions(["2222","1888","2011","2001","?","201","a444"]),(4,3,2))

    def test_pilot_checks_intermediate_training_and_export(self):
        def pilot():
            return [dict(meta=dict(sha256="same"),
                         curve=[dict(seconds=n,formed=3),dict(seconds=n+1,formed=4)])
                    for n in range(4)]
        runs=pilot()
        self.assertTrue(training.identical(runs))
        self.assertFalse(training.identical(runs[:2]))
        runs[3]["curve"][0]["formed"]=2
        self.assertFalse(training.identical(runs))
        runs=pilot()
        runs[2]["meta"]["sha256"]="different"
        self.assertFalse(training.identical(runs))
        with self.assertRaises(ValueError):
            training.report(runs,require_identical=True)

    def test_strict_answer_and_distinct_causes(self):
        for ans,flags in [(" 1999\n",(True,True,True)),("1981",(True,True,False)),
                          ("2000",(True,False,False)),("1999.",(False,False,False)),
                          ("Jahr 1999",(False,False,False)),("19991",(False,False,False))]:
            r=self.grade(ans)
            self.assertEqual((r["valid"],r["mentioned"],r["exact"]),flags)
            self.assertEqual((r["unique"],r["first"],r["last"],r["most"]),(2,False,True,True))
            self.assertNotIn(self.item.question,str(r))
        self.assertFalse(self.grade("1999","length")["exact"])
        with self.assertRaises(ValueError):
            self.grade("1999",prompt="shorter paragraph")
        with self.assertRaises(ValueError):
            self.grade("1999",tokens=17)

    def test_present_the_whole_paragraph_without_gold_derived_cues(self):
        self.assertIn(self.item.context,self.item.case().prompt)
        self.assertEqual(self.item.case(),replace(self.item,year="1981").case())
        self.assertEqual(len(y.training_text([self.item]).splitlines()),1)
        self.assertEqual(y.training_text([self.item]).count("\t"),1)
        self.assertNotEqual(y.signature([self.item]),y.signature([replace(self.item,year="1981")]))

    def test_distinct_labels_in_one_context(self):
        r=self.grade("1999")
        other=dict(r,key="other")
        self.assertEqual(list(y.contrasts([r,other])),[])
        other.update(target=y.data.sha("1981"))
        self.assertEqual(list(y.contrasts([r,other])),[[r,other]])
        self.assertEqual(y.stats([r,other])[-1],1)

    def test_unique_annotation_and_excluded_paragraph(self):
        item=self.item
        def select(text,excluded=set()):
            return list(y.select([("id",item.context,item.question,dict(text=text))],excluded))
        self.assertEqual(select(["1999"," 1999 ","im Jahr 1999"]),[item])
        self.assertEqual(select(["1999"],{item.context}),[])
        self.assertEqual(select(["19","1999 Personen"]),[])
        with self.assertRaises(ValueError):
            select(["1999","1981"])
        with self.assertRaises(ValueError):
            select(["2024"])


if __name__=="__main__":
    unittest.main()
