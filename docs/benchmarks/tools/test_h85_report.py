"""Synthetic H85 prompts, paired controls, exact decisions and TSV checks."""

import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h85_report as analysis


def sample():
    yield "\t".join(analysis.HEADER)
    for seed, arm, gap in product(analysis.SEEDS, analysis.ARMS, analysis.STORIES):
        fast = arm == "Fast" and (gap != 64 or seed <= 12208)
        end = arm == "End" and seed in (12201, 12209, 12210)
        for i in range(analysis.STORIES[gap]):
            for (season, animal), target in analysis.TARGETS.items():
                words = " ".join(target) if fast or end else "a b c d e f g"
                if arm == "Blank":
                    words = "bellt er . Draußen schneit es ."
                yield f"{seed}\t{arm}\t{gap}\t{i}\t{season}\t{animal}\t{words}"


def source(rows):
    return SimpleNamespace(open=lambda **kwargs: io.StringIO("\n".join(rows)))


class ReportTests(unittest.TestCase):
    def test_cli_rates_and_decisions(self):
        with patch("sys.argv", ["report", "input"]), patch.object(analysis, "Path", return_value=source(sample())), \
                patch("sys.stdout", new_callable=io.StringIO) as out:
            analysis.main()
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 25)
        self.assertIn("0\tBlank\t60\t33.333\t50.000\t16.667\t16.667\t83.333\t0.000\t0.000\t0.000", lines)
        self.assertIn("64\tFast\t1440" + "\t80.000"*8, lines)
        self.assertTrue(lines[-2].startswith("32\tdiagnostic\t10/10\tpass\t"))
        self.assertTrue(lines[-1].startswith("64\tprimary\t8/10\tpass\t"))
        self.assertEqual(lines[-1].split("\t")[5:], ["7", "1", "2", "50.000", "0.000"]
                         + ["100.000"]*7 + ["-100.000"]*2)

    def test_matched_controls(self):
        group = analysis.TARGETS.copy()
        self.assertEqual(group["Winter", "Hund"], tuple("bellt er . Draußen schneit es .".split()))
        group["Sommer", "Hahn"] = tuple("kräht er . Hier donnert es .".split())
        group["Winter", "Frosch"] = tuple("bellt er . Draußen schneit es .".split())
        hits = analysis.score(group)
        self.assertEqual([hits[m] for m in analysis.BASES], [5, 6, 5, 4, 40, 1, 1, 0])

    def test_exact_thresholds(self):
        arms = {a: dict(exact=81) for a in analysis.ARMS}
        arms["Fast"] = dict(groups=24, exact=96, animal_blocks=24, season_pairs=36)
        arms["End"]["exact"] = 144
        self.assertTrue(analysis.passes(arms))
        for arm in ("Static", "Erase", "Blank"):
            with patch.dict(arms[arm], exact=82):
                self.assertFalse(analysis.passes(arms))
            arms[arm]["exact"] = 80
        for field in ("exact", "animal_blocks", "season_pairs"):
            with patch.dict(arms["Fast"], {field: arms["Fast"][field] - 1}):
                self.assertFalse(analysis.passes(arms))

    def test_invalid_corpus(self):
        rows = list(sample())
        first = rows[1].split("\t")
        for idx, bad in enumerate(("12211", "Unknown", "1", "1", "Herbst", "Kuh", "a b c d e f")):
            changed = first.copy()
            changed[idx] = bad
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, "condition|tokens"):
                analysis.read(source([rows[0], "\t".join(changed)]))
        for bad in (rows[:-1], [*rows, rows[1]], [*rows[:-1], rows[-1].replace("bellt", "quakt")]):
            with self.assertRaises(ValueError):
                analysis.read(source(bad))
