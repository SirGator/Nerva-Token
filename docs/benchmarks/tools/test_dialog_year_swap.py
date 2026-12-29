import unittest
from unittest.mock import patch

import german_year_swap as sw


def experiment():
    dev=[sw.years.Item(f"fake{i}",f"{i}. Jahr 2015. Auch 1954.",f"Was {i}?","2015")
         for i in range(45)]
    trials=list(sw.examples([sw.years.Item("skip","1964.","Auch 2005?","1964"),
                             dev[0]]+dev))
    rows=[]
    for c,a,b in trials:
        target=ord(a[2])+2
        scores={m:[target,1,1.0,0.0,1.5] for m in sw.CONFIGS}
        scores["empty"]=[22,2,0.0,0.0,3.0]
        rows.append(dict(key=c.key,prompt=sw.years.data.sha(c.prompt),
                         output=a,length=15,tokens=5,finish="stop",scores=scores))
    return trials,rows


class Swapped(unittest.TestCase):
    def test_calendar_and_frames(self):
        trials,_=experiment()
        self.assertEqual(len(trials),360)
        for f in sw.FRAMES:
            dates=[a for r,a,b in trials if f in r.key]
            self.assertEqual(len(set(dates)),90)
            for column in (2,3):
                self.assertEqual(set(sw.Counter(y[column] for y in dates).values()),{9})
        for c,a,b in trials:
            self.assertEqual(set(sw.years.YEAR.findall(c.prompt)),{a})
            self.assertEqual(a[2:],b[:1:-1])
            self.assertNotIn("Auch 2005?",c.prompt)

    def test_changed_is_weaker_than_both_correct(self):
        trials,rows=experiment()
        rows[0]["finish"]="length"
        with patch.object(sw,"PANEL",sw.fingerprint(trials)):
            results,scores=sw.aggregate(rows)
            self.assertEqual(results["end"]["changed"],45)
            self.assertEqual(results["end"]["both"],44)
            self.assertEqual(results["end"]["exact"],89)
            self.assertEqual(scores["reader","intact"],[(1.,True,True)]*45)
            self.assertEqual(scores["article","empty"],[(0.,False,False)]*45)
            rows[0]["finish"]="stop"
            rows[0]["output"]=rows[1]["output"]
            stats,_=sw.aggregate(rows)
            self.assertEqual(stats["end"]["changed"],44)
            self.assertEqual(stats["end"]["exact"],89)
            self.assertEqual(stats["end"]["foil"],1)
            self.assertEqual(stats["end"]["fixed_member"],1)
            rows[0]["scores"]["empty"][2]=1.
            with self.assertRaisesRegex(ValueError,"reset"):
                sw.aggregate(rows)

    def test_equal_length_and_unchanged_prompts(self):
        trials,rows=experiment()
        with patch.object(sw,"PANEL",sw.fingerprint(trials)):
            rows[0]["length"]+=1
            with self.assertRaisesRegex(ValueError,"length"):
                sw.aggregate(rows)
            rows[0]["length"]-=1
            rows[0]["prompt"]=rows[1]["prompt"]
            with self.assertRaisesRegex(ValueError,"pairing"):
                sw.aggregate(rows)
