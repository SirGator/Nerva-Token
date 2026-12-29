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

    def test_profile_requires_matching_fingerprints_and_complete_rotations(self):
        import csv
        import dialog_profile as profile
        path=Path(__file__).resolve().parents[1]/"dialog-interleave"/"shared-python-29.tsv"
        with path.open() as f:
            rows=list(csv.DictReader(f,delimiter="\t"))
        shape,t=profile.summarize(rows)
        self.assertEqual(shape,(1220,47620,32,42,3))
        self.assertEqual(len(t),4)
        for k,value in [("round","9"),("sha256","0"*64),("edges","5"),("forward_ms","nan")]:
            bad=rows.copy()
            bad[0]={**rows[0],k:value}
            with self.assertRaises(ValueError):
                profile.summarize(bad)
        with self.assertRaises(ValueError):
            profile.summarize(rows[1:])
