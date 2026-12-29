"""Synthetic tests independent of DuckDB, weights and GermanQuAD text."""
import unittest
import io
import contextlib
import json
from pathlib import Path

from german_reading import Case, grade, select, word_f1, report


class Reading(unittest.TestCase):
    def test_public_metrics_cover_the_same_questions(self):
        root=Path(__file__).resolve().parents[1]/"german-reading"
        expected=None
        for model in ("base","mixed","qwen"):
            item=json.loads((root/(model+".json")).read_text())
            with contextlib.redirect_stdout(io.StringIO()):
                report(item)
            rows=item["rows"]
            panel=[(r["key"],r["prompt_sha256"],r["band"],r["context_bytes"]) for r in rows]
            expected=expected or panel
            self.assertEqual(expected,panel)
            for row in rows:
                self.assertTrue({"text","labels","prompt"}.isdisjoint(row))
                self.assertTrue(0<=row["f1"]<=1 and 1<=row["tokens"]<=96)
                if row["exact"]:
                    self.assertEqual(row["f1"],1)

    def test_strict_length_bands_unique_and_label_independent(self):
        rows=[]
        for n in (1000,2000,3200):
            for i in range(25):
                paragraph=str(i).zfill(2)+"ä"*((n-2)//2)
                rows.append((f"{n}-{i}",paragraph,f"Q{n}-{i}",["a"]))
            rows.append((f"duplicate-{n}",paragraph,"Q",["b"]))
        a=list(select(rows))
        b=list(select([(i,c,q,None) for i,c,q,_ in reversed(rows)]))
        self.assertEqual(a,b)
        self.assertEqual([hi for hi,*_ in a],[1000]*24+[2000]*24+[3200]*24)
        self.assertEqual(len(set(c for _,_,c,_ in a)),72)
        self.assertEqual(len(set(q for _,_,_,q in a)),72)
        with self.assertRaises(ValueError):
            list(select(rows[:23]))

    def test_matching(self):
        self.assertEqual(word_f1("rot blau blau","blau, ROT"),4/5)
        self.assertEqual(word_f1("Straße","STRASSE"),1)
        self.assertEqual(word_f1(".","?"),0)
        self.assertEqual(word_f1(".","."),1)
        self.assertEqual(word_f1("","Apfel"),0)

    def test_evaluation_hides_text_and_honours_alternatives(self):
        case=Case("item","Absatz")
        meta=(1000,6,["blau","rot"])
        row=dict(key=case.key,prompt=case.prompt,prompt_tokens=2,tokens=3,stop="stop",text=" rot\n")
        scored=grade(row,case,meta)
        self.assertTrue(scored["exact"])
        self.assertEqual(scored["f1"],1)
        self.assertTrue({"text","prompt","labels"}.isdisjoint(scored))
        changed=grade(dict(row,text="Rot!"),case,meta)
        self.assertFalse(changed["exact"])
        self.assertEqual(changed["f1"],1)
        invalid=grade(dict(row,stop="invalid"),case,meta)
        self.assertFalse(invalid["exact"])
        self.assertEqual(invalid["f1"],0)
        for changes in (dict(prompt="anderer"),dict(key="anderer"),dict(tokens=97),
                        dict(prompt_tokens=0),dict(stop="bad"),dict(stop="length")):
            with self.assertRaises(ValueError):
                grade(dict(row,**changes),case,meta)


if __name__=="__main__":
    unittest.main()
