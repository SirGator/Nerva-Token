from collections import Counter
import unittest

import dialog_identifier_probe as probe
import dialog_identifiers as task
import dialog_identifier_runs as runs
import dialog_lexicon as lex


class Identifiers(unittest.TestCase):
    def test_alignment(self):
        left,right=[runs.corpus(v).splitlines() for v in task.VARIANTS]
        self.assertEqual(len(left),8064)
        self.assertEqual(sum(a!=b for a,b in zip(left,right,strict=True)),2688)
        for k in (0,1):
            a,b=[[r.split("\t")[k].encode() for r in rows] for rows in (left,right)]
            self.assertEqual(list(map(len,a)),list(map(len,b)))
            self.assertEqual(Counter(b"".join(a)),Counter(b"".join(b)))
        self.assertEqual(sum(len(s.encode()) for s in left),718396)
        self.assertEqual(sum(1+len(s.split("\t")[1]) for s in left),65646)
        for v in task.VARIANTS:
            names={e.name for e in task.samples(v)}
            self.assertTrue(set(task.ascii_lowercase)<=names)
            self.assertTrue(names.isdisjoint(e.name for e in task.panel()))

    def test_shared_lexicon_excludes_every_exchange(self):
        rows = [runs.corpus(v).splitlines() for v in task.VARIANTS]
        ids = list(map(int, lex.selection().splitlines()))
        self.assertEqual(len(ids), 5376)
        self.assertEqual(ids, [i for i,(a,b) in enumerate(zip(*rows, strict=True)) if a==b])
        self.assertEqual(sum(q.name not in lex.SINGLE and q.name[::-1] not in lex.SINGLE
                             for q in task.panel()), 448)

    def test_cell_controls_leave_training_plan_and_vocabulary_fixed(self):
        default=lex.recipe(16464,2)
        memory=default.index("--initial-memory")+1
        gate=default.index("--cell-gate")+1
        for arm in lex.CELLS:
            actual=lex.recipe(16464,2,arm)
            expected=default.copy()
            if arm in ("memory","both"):
                expected[memory]=0.3
            if arm in ("gate","both"):
                expected[gate:gate+3]=[-4,8,-0.5]
            self.assertEqual(actual,expected)
        self.assertEqual(default[memory],0.65)
        self.assertEqual(default[gate:gate+3],[-1,4,-0.5])
        with self.assertRaises(ValueError):
            lex.recipe(16464,2,"new")

    def test_move_keeps_all_input_bytes(self):
        items=list(probe.questions())
        self.assertEqual(Counter(k for k,_,_ in items),Counter(original=512,last=512,alone=64))
        last=[(q,x) for k,q,x in items if k=="last"]
        alone=[q for k,q,_ in items if k=="alone"]
        self.assertEqual(len(set(alone)),64)
        for t,(q,name) in zip(task.panel(),last,strict=True):
            self.assertEqual(Counter(probe.codes(q)),Counter(probe.codes(t.prompt)))
            self.assertEqual(t.name,name)
            self.assertTrue(q.endswith(name))

    def test_pairing(self):
        tasks=runs.prompts()[-512:]
        rows=[]
        for c in tasks:
            rows.append(dict(key=c.key,prompt=c.prompt,text=c.answer,stop="stop",tokens=6))
        counts=runs.letters(rows)
        self.assertEqual((counts["pair_correct"],counts["pair_name"],counts["unchanged"]),(256,256,0))
        for i in range(1,len(rows),2):
            rows[i]["text"]=rows[i-1]["text"]
        counts=runs.letters(rows)
        self.assertEqual((counts["correct"],counts["pair_name"],counts["reverse"],counts["unchanged"]),
                         (256,0,256,256))
        with self.assertRaises(ValueError):
            runs.letters(rows[:-1])
