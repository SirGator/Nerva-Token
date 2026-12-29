from collections import Counter
import contextlib
import hashlib
import gzip
import json
from pathlib import Path
import dialog_activity as activity
import dialog_interruption as interruption
import dialog_background as background
import io
import unittest

import dialog_history as h


class History(unittest.TestCase):
    def test_interruption_changes_only_one_relevant_fact(self):
        rows=list(interruption.panel())
        self.assertEqual(len(set(case.prompt for case,*_ in rows)),480)
        for (c,g,n,a),(d,g2,n2,b) in zip(rows[::2],rows[1::2],strict=True):
            self.assertEqual((g,n),(g2,n2))
            self.assertNotEqual(a,b)
            self.assertEqual(sum(u!=v for u,v in zip(c.prompt.split(),d.prompt.split(),strict=True)),1)
        plan=dict(background.plans(16452))
        self.assertEqual(plan["combined"],plan["history"]+background.WRITES)
        self.assertEqual(plan["local"],plan["plain"]+background.WRITES)
        self.assertEqual(plan["history"],plan["plain"]+["--background","background.txt",32])

    def test_strata_and_no_answer_column(self):
        queries=list(h.panel())
        self.assertEqual(len(set(q for _,q,_ in queries)),160)
        self.assertEqual(Counter(g for g,_,_ in queries),dict(position=32,word=48,expression=48,fact=32))
        payload=iter(h.input_text())
        for name,n,mode in h.plan():
            header=next(payload).rstrip().split("\t")
            self.assertEqual(header,[mode,h.TEXT[name].encode().hex(),str(n),"160"])
            for _,q,_ in queries:
                self.assertEqual(next(payload).rstrip().split("\t"),[str(h.LIMIT),q.encode().hex()])
        self.assertIsNone(next(payload,None))

    def test_interventions_match_the_measured_checkpoint(self):
        root=Path(__file__).resolve().parents[1]/"dialog-history"
        measures=json.loads((root/"activity-mixed.json").read_text())
        self.assertEqual(set(measures["results"]),set(activity.RULES))
        with contextlib.redirect_stdout(io.StringIO()):
            activity.summarize(measures)
            for name in activity.RULES:
                label="mixed" if name=="trained" else f"mixed-{name}"
                data=json.loads(gzip.decompress((root/(label+".json.gz")).read_bytes()))
                self.assertEqual(data["model"],measures["model"])
                self.assertEqual(data.get("write_override"),activity.RULES[name])
                if name!="trained":
                    self.assertEqual(data["engine"],measures["engine"])
                h.summarize(data)
            self.assertTrue(all(r["clipped"]==0 for r in measures["results"]["sensitive"]["rows"]))
            measures["results"]["sensitive"]["rows"][1]["ticks"]+=1
            with self.assertRaisesRegex(ValueError,"invalid state"):
                activity.summarize(measures)

    def test_mismatch_and_reset_controls(self):
        lines=[]
        for _,n,mode in h.plan():
            ticks=0 if mode=="reset" else 3*n
            lines.append(f"{n}\t{ticks}\t160\n")
            lines+=["stop\t5\t1\t\t1\n"]*160
        data=dict(model="toy",elapsed_s=1,peak_rss_kib=1,period=3,trials=h.parse(iter(lines)),
                  input=hashlib.sha256("".join(h.input_text()).encode()).hexdigest())
        with contextlib.redirect_stdout(io.StringIO()):
            scores=h.summarize(data)
            self.assertEqual(scores["fact",0,"intact"][:8],[0,0,0,160,160,0,0,1])
            reset=next(t for t in data["trials"] if t["mode"]=="reset")
            reset["ticks"]=1
            with self.assertRaisesRegex(ValueError,"clock"):
                h.summarize(data)
            reset["ticks"]=0
            reset["rows"][0][2]="31"
            with self.assertRaisesRegex(ValueError,"reset"):
                h.summarize(data)


if __name__=="__main__":
    unittest.main()
