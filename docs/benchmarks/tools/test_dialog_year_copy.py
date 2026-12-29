from collections import Counter
import unittest

import dialog_year_copy as copy


class TestYearCopy(unittest.TestCase):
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
