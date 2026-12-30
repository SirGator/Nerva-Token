import contextlib
import gzip
import io
import json
from pathlib import Path
import unittest

import dialog_interleave as bench


class Interleave(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).resolve().parents[1]/"dialog-interleave"/"pilot.json.gz"
        self.data=json.loads(gzip.decompress(path.read_bytes()))

    def test_only_duration_can_vary_in_learning_path(self):
        rows=self.data["experiments"]["python"]
        with contextlib.redirect_stdout(io.StringIO()):
            bench.report(self.data)
        rows[0]["curve"][3]["train_nll"]="0.11"
        with self.assertRaisesRegex(ValueError,"training path"):
            bench.report(self.data)

    def test_reject_swapped_order_and_changed_model(self):
        rows=self.data["experiments"]["python"]
        rows.reverse()
        with self.assertRaisesRegex(ValueError,"settings"):
            bench.report(self.data)
        rows.reverse()
        rows[0]["meta"]["sha256"]="1"*64
        with self.assertRaisesRegex(ValueError,"final model"):
            bench.report(self.data)

    def test_all_repetitions_match_both_training_paths(self):
        path=Path(__file__).resolve().parents[1]/"dialog-interleave"/"repeat.json.gz"
        record=json.loads(gzip.decompress(path.read_bytes()))
        self.assertEqual(record["plan"],"repeat")
        with contextlib.redirect_stdout(io.StringIO()):
            bench.report(record)

    def test_both_three_phase_jobs(self):
        for name in ("python","years"):
            data,settings=bench.setup(name,512)
            self.assertEqual(len(data),512)
            self.assertEqual(settings[:2],[4,32])
            self.assertIn("plastic",settings)
            self.assertNotIn("--cuda-interleave",settings)
            self.assertEqual(len(bench.format_pairs(data).splitlines()),512)

    def test_dialog_tapes_share_examples_but_have_distinct_widths(self):
        reference,_=bench.setup("python",512)
        widths=[]
        for name in bench.PLANS["dialogs"][2]:
            data,settings=bench.setup(name,512)
            self.assertEqual(data,reference)
            turns=settings[settings.index("--turns")+1] if "--turns" in settings else 1
            widths.append(settings[1]//turns)
        self.assertEqual(widths,[64,32,16,8])

    def test_dialog_archive_matches_through_finetuning(self):
        path=Path(__file__).resolve().parents[1]/"dialog-interleave"/"dialogs.json.gz"
        archive=json.loads(gzip.decompress(path.read_bytes()))
        self.assertEqual(archive["plan"],"dialogs")
        with contextlib.redirect_stdout(io.StringIO()):
            bench.report(archive)

    def test_all_lane_counts_preserve_preflight_tensors(self):
        import csv
        import dialog_profile as profile
        base=Path(__file__).resolve().parents[1]/"dialog-interleave"/"widths"
        for width in (8,16,32,64):
            keys=set()
            for name in ("widths","rows","double","selected"):
                with (base/f"{name}-{width}.tsv").open() as f:
                    rows=list(csv.DictReader(f,delimiter="\t"))
                self.assertEqual(len(rows),48 if name=="selected" else 32)
                self.assertEqual(profile.summarize(rows)[0],(1220,47620,width,42,2))
                keys.update((r["oja"],r["sha256"]) for r in rows)
            self.assertEqual(len(keys),2)

    def test_profile_requires_matching_fingerprints_and_complete_rotations(self):
        import csv
        import dialog_profile as profile
        path=Path(__file__).resolve().parents[1]/"dialog-interleave"/"shared-python-29.tsv"
        with path.open() as f:
            rows=list(csv.DictReader(f,delimiter="\t"))
        shape,t=profile.summarize(rows)
        self.assertEqual(shape,(1220,47620,32,42,3))
        self.assertEqual(len(t),4)
        for width in (8,16,64):
            changed=[{**r,"batch":str(width)} for r in rows]
            self.assertEqual(profile.summarize(changed)[0][2],width)
        with self.assertRaises(ValueError):
            profile.summarize([{**r,"batch":"17"} for r in rows])
        for k,value in [("round","9"),("sha256","0"*64),("edges","5"),("forward_ms","nan")]:
            bad=rows.copy()
            bad[0]={**rows[0],k:value}
            with self.assertRaises(ValueError):
                profile.summarize(bad)
        with self.assertRaises(ValueError):
            profile.summarize(rows[1:])
