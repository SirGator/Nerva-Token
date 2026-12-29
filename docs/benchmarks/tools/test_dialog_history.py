from collections import Counter
import contextlib
import hashlib
import io
import unittest

import dialog_history as h


class History(unittest.TestCase):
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
