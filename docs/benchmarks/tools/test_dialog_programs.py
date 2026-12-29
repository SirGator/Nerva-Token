from collections import Counter
from pathlib import Path
import tempfile
import unittest

import dialog_programs as p
import dialog_program_runs as runs


class Programs(unittest.TestCase):
    def test_equal_supervision_and_lexical_mass(self):
        for a,b in zip(p.samples(False),p.samples(True),strict=True):
            self.assertEqual(a.answer,b.answer)
            self.assertEqual(a.key,b.key)
            self.assertEqual(Counter(a.prompt.split()),Counter(b.prompt.split()))
        with tempfile.TemporaryDirectory() as tmp:
            for variant,digest in runs.HASHES.items():
                root=Path(tmp)/variant
                self.assertEqual(p.write(root,variant),digest)
                with self.assertRaises(FileExistsError):
                    p.write(root,variant)
        self.assertEqual(runs.recipe(16459)[1:3],[32,256])

    def test_novel_two_digit_operands(self):
        full,_=runs.panel()
        reserved={c.n for c in full if c.group=="digits"}
        self.assertEqual(reserved,p.RESERVED_NUMBERS)
        counts=Counter()
        for a,b in zip(p.samples(True),p.samples(True,width=True),strict=True):
            self.assertEqual((a.key,a.name,a.op),(b.key,b.name,b.op))
            self.assertNotIn(b.n,reserved)
            if a!=b:
                self.assertEqual(b.n//10,a.n)
                self.assertEqual(a.prompt,b.prompt.replace(str(b.n),str(a.n)))
                counts[b.n]+=1
        self.assertEqual(set(counts),set(range(10,100))-reserved)
        self.assertEqual(sum(counts.values()),2688)

    def test_disjoint_digit_error_types(self):
        for target,actual,expected in [(22,22,"correct_number"),(22,2,"one_given_digit"),
                                       (54,45,"reversed_number"),(54,44,"repeated_digit"),
                                       (30,3,"one_given_digit"),(30,0,"one_given_digit"),
                                       (67,39,"other_number")]:
            self.assertEqual(runs.digit_error(target,actual),expected)
        with self.assertRaises(ValueError):
            runs.digit_error(9,99)

    def test_disjoint_panels(self):
        full,subset=runs.panel()
        self.assertEqual(Counter(x.group for x in full),{g:256 for g in p.GROUPS})
        self.assertEqual(Counter((x.group,x.op) for x in subset),{(g,op):4 for g in p.GROUPS for op in p.OPS})
        self.assertTrue(set(subset).issubset(full))
        self.assertEqual(len(set(x.key for x in full)),1280)
        seen={x.answer for x in p.samples(True)}
        for x in full:
            self.assertNotIn(x.answer,seen)
            self.assertEqual(p.parts(x.answer),(x.name,x.op,x.n))

    def test_markdown_is_never_an_official_hit(self):
        case=next(p.panel())
        for wrapped in ["`"+case.answer+"`","```python\n"+case.answer+"\n```"]:
            row=dict(key=case.key,prompt=case.prompt,text=wrapped,tokens=12,stop="stop")
            self.assertEqual(p.grade(case,row)["correct"],0)
            self.assertEqual(p.grade(case,row)["format_only"],1)
            self.assertEqual(p.grade(case,dict(row,stop="length"))["format_only"],0)
        for text in ["`x + 2`\nexplanation","`x` + `2`","```py\nx += 2\n```","`print(x+2)`"]:
            self.assertIsNone(p.markdown_only(text))

    def test_only_bounded_syntax_counts(self):
        for s in ("print(x + 2)","x + 2 # code","x + 2; 3","x[1:3]","x + True","x > 3 < 4",
                  "data[1+2]","x + 2.0","1 - x","x + (","x or x","x = 2","x // x",
                  "x.__class__","x+2\nx+3","x"+" "*200+"+2","x+2\x00"):
            self.assertIsNone(p.parts(s),s)
        for text,expected in [(" (2+x) ",("x","+",2)),("2>wert",("wert","<",2)),
                              ("netto[4]",("netto","[]",4)),("i//2",("i","//",2))]:
            self.assertEqual(p.parts(text),expected)
        case=next(p.panel())
        row=dict(key=case.key,prompt=case.prompt,text=case.answer,tokens=5,stop="stop")
        self.assertEqual(p.grade(case,row)["correct"],1)
        self.assertEqual(p.grade(case,dict(row,stop="length",tokens=32))["correct"],0)
        with self.assertRaises(ValueError):
            p.grade(case,dict(row,prompt="other"))


if __name__=="__main__":
    unittest.main()
