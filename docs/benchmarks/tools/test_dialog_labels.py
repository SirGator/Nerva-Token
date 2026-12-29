from collections import Counter
import contextlib
import io
import unittest

import dialog_label_runs as runs
import dialog_labels as task


class Labels(unittest.TestCase):
    def test_matched_inputs(self):
        with contextlib.redirect_stdout(io.StringIO()):
            task.audit()
        source=list(task.task.samples("crossed"))
        reserve={x.prompt for x in runs.prompts()}
        for v in task.VARIANTS:
            self.assertEqual(task.p.sha(task.corpus(v)),runs.HASHES[v])
            counts=Counter()
            for item,base in zip(task.samples(v),source,strict=True):
                self.assertEqual(item.answer,base.answer)
                self.assertNotIn(item.prompt,reserve)
                clean=item.prompt
                for mark in ("M","Q"):
                    token=f"[{mark}]"
                    if token in item.prompt:
                        counts[mark,item.op,item.prompt.startswith(token)]+=1
                        clean=item.prompt.replace(token,"").strip()
                self.assertEqual(clean,base.prompt)
            for op in task.p.OPS:
                for first in (True,False):
                    self.assertEqual(counts["M",op,first],task.count_m(v,op)//2)
                    self.assertEqual(counts["M",op,first]+counts["Q",op,first],392)

    def test_contrasts(self):
        items=runs.prompts()
        self.assertEqual(task.p.fingerprint(items),runs.PANEL)
        self.assertEqual(len(set(x.prompt for x in items)),2016)
        items=items[1536:]
        rows=[dict(key=c.key,prompt=c.prompt,text=c.answer,stop="stop",ids=[1],
                   tokens=1,prompt_tokens=1) for c in items]
        with contextlib.redirect_stdout(io.StringIO()):
            for case in (False,True):
                if case:
                    for q,r in zip(items,rows,strict=True):
                        r["text"]=f"{q.name} * {q.n}"
                data=runs.contrast(items,rows)
                for z in data.values():
                    self.assertEqual(z["true_star"],20)
                    self.assertEqual(z["false_star"],140 if case else 0)
                    self.assertEqual(z["correct"],20 if case else 160)
            rows[-1]["prompt_tokens"]+=1
            with self.assertRaises(ValueError):
                runs.contrast(items,rows)

    def test_matched_exposures_do_not_prevent_other_operator_collapses(self):
        import json, gzip
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]/"dialog-labels"
        for variant,check,expected in [("tied","<",71),("balanced","-",95),("uniform","*",41)]:
            data=json.loads(gzip.decompress((root/f"{variant}-16463.json.gz").read_bytes()))
            with contextlib.redirect_stdout(io.StringIO()):
                _,out=runs.score(data)
            self.assertEqual(out["Markdown"]["chosen_"+check],expected)
