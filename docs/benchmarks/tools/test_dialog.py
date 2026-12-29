"""Protect instruction splits, position controls and exact field scoring."""
from collections import Counter
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import assistant_cases
import dialog_fields
import dialog_gate
import dialog_contrast as probes
import dialog_position as position
import dialog_practice as practice
import dialog_results as audit


class DialogTest(unittest.TestCase):
    def test_confirmation_switches_order_with_seed(self):
        plan = list(dialog_gate.plans(True))
        self.assertEqual(len(plan),12)
        for k in range(6):
            a,b = plan[2*k:2*k+2]
            self.assertEqual(a[:11],b[:11])
            self.assertEqual(a[7],16453+k)
            control,gated = (a,b) if k%2==0 else (b,a)
            self.assertEqual(control[11:],[])
            self.assertEqual(gated[11:],["--cell-gate",-1,4,-0.5])
        self.assertEqual(len(list(dialog_gate.plans(False))),5)

    def test_probe_archive_checks_control_and_candidates(self):
        from contextlib import redirect_stdout
        import io
        root = Path(__file__).resolve().parents[1]
        models = json.loads(gzip.decompress((root/"dialog-gate.json.gz").read_bytes()))
        keys = {r["metadata"]["sha256"] for r in models["results"]}
        for name in ("mixed","reference","current"):
            data = json.loads(gzip.decompress((root/"dialog-contrast"/(name+".json.gz")).read_bytes()))
            self.assertIn(data["model"],keys)
            with redirect_stdout(io.StringIO()):
                result = probes.summarize(data)
            self.assertEqual(len(result),32)
            self.assertEqual(len(result["name","language","intact"]),64)
            self.assertEqual(len(data["rows"]),2496)
            data["rows"][6][8]+=1
            with self.assertRaisesRegex(ValueError,"empty control"):
                probes.summarize(data)

    def test_inventory(self):
        data = practice.inventory()
        self.assertEqual(Counter(row[1] for row in data),
                         {"train":6130,"pair":786,"language":738})
        self.assertEqual(len(practice.development()),402+786+738)
        self.assertTrue(set(case.prompt for case in assistant_cases.questions())
                        .isdisjoint(q for _,_,q,_ in data))
        self.assertEqual(len({q for _,_,q,_ in data}),len(data))
        train = set(audit.training("practice"))
        self.assertEqual(set(audit.training("position"))-train,set())
        with tempfile.TemporaryDirectory() as path:
            position.write(Path(path))
            tsv = Path(path,"train.tsv").read_text(encoding="utf-8").splitlines()
            self.assertEqual([tuple(r.split("\t")) for r in tsv],audit.training("position"))

    def test_position_pairs(self):
        rows = list(position.examples())
        self.assertEqual(Counter(r[0] for r in rows),{"train":1792,"pair":128,"language":32})
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            self.assertEqual(a[:4],b[:4])
            split,_,i,j = a[:4]
            self.assertEqual((a[4],b[4]),(0,1))
            self.assertNotEqual(i,j)
            self.assertEqual((a[-1],b[-1]),(position.WORDS[i],position.WORDS[j]))
            self.assertEqual(split=="train", j!=(i^1))

    def test_json(self):
        target = '{"name":"Lina","nr":1}'
        rows = [dict(split="pair",group="json",text=text,target=target,stop="stop") for text in
                ['{"nr":1,"name":"Lina"}','{"name":"Lina","nr":true}', '{"name":"A","nr":1}',
                 '{"name":"Lina","nr":7}', '{"name":"A","name":"Lina","nr":1}', '[]']]
        rows.append(dict(rows[0],stop="length"))
        self.assertEqual(dialog_fields.fields(rows,"pair"),
                         dict(cases=7,parsed=5,schema=3,text=2,number=2,both=1))

    def test_archive_cannot_silently_change_split_or_answer(self):
        root = Path(__file__).resolve().parents[1]
        package = json.loads(gzip.decompress((root/"dialog-practice.json.gz").read_bytes()))
        run = package["results"][0]
        rows = run["answers"]
        args = (run["metadata"],run["curve"],rows,audit.training("practice"),
                list(audit.expected("practice")),"practice")
        audit.inspect_run(*args)
        for key,new in [("prompt",""), ("correct",not rows[0]["correct"]),("split","excluded")]:
            old = rows[0][key]
            rows[0][key] = new
            with self.assertRaises(ValueError):
                audit.inspect_run(*args)
            rows[0][key] = old


if __name__=="__main__":
    unittest.main()
