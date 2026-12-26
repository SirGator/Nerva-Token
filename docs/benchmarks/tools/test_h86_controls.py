"""Synthetic H86 width, reference and replication checks."""

import unittest
from io import StringIO
from itertools import product
from unittest.mock import patch

import h86_controls as analysis
from test_h85_report import source


def sample(run):
    if run == "replica":
        seeds, arms, header = analysis.FRESH, analysis.REPLICA, analysis.REPLICA_HEADER
    elif run == "width":
        seeds, arms, header = analysis.SEEDS, analysis.WIDTH, analysis.WIDTH_HEADER
    else:
        seeds, arms, header = analysis.SEEDS, ("Original/256",), analysis.h86_report.HEADER
    yield "\t".join(header)
    for seed, arm, filler in product(seeds, arms, analysis.FILLERS):
        extra = 8 if seed <= (12208 if filler == "Balanced" else 12207) else 7
        exact = {"128": 72, "256": 144, "Original/256": 72, "Original/128": 36,
                 "Matched/128": 72 + extra, "Matched/256": 90}[arm]
        fields = ("256", "48", "Fast", filler, "Reweighted") if run == "baseline" else (*arm.split("/"), filler)
        for i, (story, case) in enumerate(product(analysis.STORIES, analysis.TARGETS)):
            words = list(analysis.TARGETS[case])
            if i >= exact:
                words[4] = "regnet"
            yield "\t".join(map(str, (seed, *fields, story, *case, " ".join(words))))


class ControlTests(unittest.TestCase):
    def test_cli_rates_and_paired_differences(self):
        files = {k: source(sample(k)) for k in ("width", "replica", "baseline")}
        files["width"].with_name = lambda name: files["baseline"]
        with patch("sys.argv", ["report", "width", "replica"]), \
                patch.object(analysis, "Path", files.__getitem__), patch("sys.stdout", new_callable=StringIO) as out:
            analysis.main()
        text = out.getvalue()
        self.assertIn("width\tOriginal/256\tBalanced\t1440\t100.000" + "\t50.000"*4, text)
        self.assertIn("width\tOriginal/128\tOriginal/256\tBalanced\t-25.000\t0/10\tno", text)
        self.assertIn("width\tMatched/128\tOriginal/256\tBalanced\t5.417\t8/10\tyes", text)
        self.assertIn("width\tMatched/128\tOriginal/256\tDrawn\t5.347\t7/10\tno", text)
        self.assertIn("width\tMatched/256\tOriginal/256\tBalanced\t12.500\t10/10\tyes", text)
        self.assertIn("replica\t256\t128\tDrawn\t50.000\t10/10\tyes", text)

    def test_reference_and_design(self):
        width, ref, replica = (list(sample(run)) for run in ("width", "baseline", "replica"))
        for bad in (ref[:-1], [*ref, ref[1]], [*ref[:-1], ref[-1].replace("regnet", "hagelt")]):
            with self.assertRaises(ValueError):
                analysis.read(source(width), source(bad))
        for bad in (replica[:-1], [*replica, replica[1]], [replica[0], replica[1].replace("12301", "12201")],
                    [replica[0], replica[1].replace(" er ", "  er ")]):
            with self.assertRaises(ValueError):
                analysis.read(source(bad))
        for old, new in (("Original", "Unknown"), ("256", "512"), ("12201", "12301"), ("Hund", "Katze")):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, "condition"):
                analysis.read(source([width[0], width[1].replace(old, new)]), source(ref))
