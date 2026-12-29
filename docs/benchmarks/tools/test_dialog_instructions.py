from collections import Counter
import contextlib
import io
import unittest

import dialog_instructions as c
import dialog_wording as w


class Instructions(unittest.TestCase):
    def test_reserved_pairs(self):
        rows=c.cases()
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            self.assertEqual(a.answer,b.answer)
            self.assertEqual(a.prompt.removesuffix(c.HINTS["brief"]),b.prompt.removesuffix(c.HINTS["clear"]))
            self.assertEqual(c.p.parts(a.answer),(a.name,a.op,a.n))
        self.assertEqual(Counter((a.group,a.op) for a in rows),
                         Counter({(g,op):8 for g in c.GROUPS for op in c.p.OPS}))
        for data in (c.p.samples(True),c.p.samples(True,width=True),w.samples("linked"),w.samples("crossed")):
            c.check_training(data)
        with self.assertRaises(ValueError):
            c.check_training(iter(rows))
        old=list(c.p.panel())+list(w.fresh())
        self.assertFalse({a.prompt for a in rows} & {r.prompt for r in old+list(c.p.CASES)})
        self.assertEqual({a.answer for a in rows}&{r.answer for r in old},
                         {a.answer for a in rows if a.group=="known"})

    def test_both_answers_must_be_unwrapped_and_stopped(self):
        run=dict(panel=c.PANEL,elapsed_s=1,peak_rss_kib=1,model="toy",sha256="dummy",records=[
            dict(key=a.key,prompt=a.prompt,prompt_tokens=5,tokens=5,stop="stop",text=a.answer)
            for a in c.cases()])
        run["records"][1]["text"]="`"+run["records"][1]["text"]+"`"
        run["records"][2]["stop"]="length"
        with contextlib.redirect_stdout(io.StringIO()):
            total=c.report(run)["all"]
        self.assertEqual((total["brief"],total["clear"],total["both"]),(159,159,158))
        self.assertEqual((total["wrapped_clear"],total["limit"]),(1,1))
        run.update(model="crossed-e18")
        with self.assertRaises(ValueError):
            c.report(run)
