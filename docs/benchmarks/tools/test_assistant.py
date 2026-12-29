from collections import Counter
import json
import unittest

from assistant_cases import CASES, fingerprint
from assistant_eval import correct, metrics

EXAMPLES = ("3*x+2","x%2 == 0","max(0,min(10,x))","max(x) - min(x)",
            "x[-1]","sum(x[1:])","sorted(x)","x[::-1]","x.strip().lower()","x == x[::-1]")


def controls():
    expr = iter(EXAMPLES)
    for c in CASES:
        if c.kind=="expression":
            text = next(expr)
        elif c.kind=="json":
            text = json.dumps(c.answer,ensure_ascii=False)
        else:
            text = c.answer or ""
        yield dict(key=c.key,prompt=c.prompt,text=text,stop="stop",tokens=1)


class TestSuite(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(set(c.key for c in CASES)),66)
        self.assertEqual(Counter(c.kind for c in CASES),{"text":40,"json":10,"expression":10,"open":6})
        self.assertEqual(fingerprint(),"02e7c760ea0ef2cb1b3010484efdc68ffbe1ce584563ed8266b2594dade6455a")

    def test_controls(self):
        data = list(controls())
        self.assertEqual(metrics(data)["correct"],60)
        self.assertEqual(metrics(data)["context_pairs"],5)
        for r in data:
            r.update(stop="unsupported",text="",tokens=0)
        self.assertEqual(metrics(data)["correct"],0)
        self.assertEqual(metrics(data)["context_pairs"],0)

    def test_coverage(self):
        data = list(controls())
        for wrong in (data[:-1], data[::-1], data[1:]+data[-1:],
                      [dict(data[0],tokens=97)]+data[1:],
                      [dict(data[0],stop="unsupported")]+data[1:]):
            with self.assertRaises(ValueError):
                metrics(wrong)

    def test_json(self):
        c = CASES[11]
        self.assertTrue(correct(c,'{"erledigt":false,"ticket":"L-72"}'))
        for value in ("0","null","true",'false,"erledigt":false'):
            self.assertFalse(correct(c,'{"ticket":"L-72","erledigt":'+value+'}'))

    def test_language(self):
        for c in CASES[:60]:
            self.assertFalse(correct(c,""),c.key)
        for text in ("3*x+1","import os","__import__('os')", "x.__class__",
                     "abs.__call__(x)","x**999999", "3*x+2# hi",
                     "3*x+2+0*len(' '*10**8)", "(x for x in x)", "1/0",
                     "3*x+2 if True else 1", "3*x+2+0*len('%9999999d'%1)",
                     "(3*x+2)+0*10" + "+0"*30):
            self.assertFalse(correct(CASES[50],text),text)
        self.assertFalse(correct(CASES[51],"1-x%2"))
        self.assertFalse(correct(CASES[59],"x[0]==x[-1]"))
