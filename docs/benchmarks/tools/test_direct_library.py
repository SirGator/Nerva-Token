"""Small in-memory schedule checks without local corpora or CUDA."""
import contextlib
import io
import unittest
from unittest.mock import patch

from direct_library import VALID, STEPS, audit, plan, unique
from pathlib import Path


def fixture(selection=None):
    rows, counts = [], []
    arms, seeds, books, stage = plan(selection)
    for arm in arms:
        for seed in seeds:
            seq = [("validation", step, book) for step in STEPS for book in VALID]
            if selection:
                seq += [(s, 4096, b) for s in ("test", "no-write") for b in books]
            for part, n, b in seq:
                phase = "Development" if n <= 1024 else "Consolidation" if n <= 2048 else "FineTuning"
                rows.append(dict(strategy=arm, seed=seed, stage=part, updates=n, book=b, cells=526, k=2, scale="loop",
                                 unique=unique(arm), phase=phase, scored=5632 if part == "validation" else 11264,
                                 train_targets=88*n, nll=4 if n == 0 else 3 if arm == "full" else 3.1, hits=42,
                                 backend="cuda", model_bytes=1024, sha256="01"*32, samples=30,
                                 sampled_peak_mib=130, elapsed_seconds=30, train_seconds=n/200, peak_rss_kib=8192))
        counts.extend(dict(strategy=arm, order=k, stage=stage, train_targets=22*unique(arm),
                           book=b, scored=11264 if selection else 5632, nll=4.2, hits=2)
                      for b in books for k in range(1, 5))
    return rows, counts


def report(rows, counts, winner=None):
    with patch("direct_library.read", side_effect=[rows, counts]), contextlib.redirect_stdout(io.StringIO()):
        return audit(Path("."), (526, 2, "loop"), winner)


class LibraryAudit(unittest.TestCase):
    def test_select_and_replicate(self):
        winner = report(*fixture())
        self.assertEqual(winner, "full")
        report(*fixture(winner), winner)
        report(*fixture("single"), "single")

    def test_mismatched_budget_graph_or_start_is_rejected(self):
        for key, value in (("train_targets", 99), ("nll", 9.), ("book", 46), ("k", 1),
                           ("phase", "FineTuning"), ("unique", 9), ("sha256", "00"*32)):
            with self.subTest(key=key):
                rows, counts = fixture()
                rows[0][key] = value
                with self.assertRaises(ValueError):
                    report(rows, counts)

    def test_matched_counts_and_unique_trials_are_required(self):
        rows, counts = fixture()
        with self.assertRaises(ValueError):
            report(rows+[rows[0]], counts)
        with self.assertRaises(ValueError):
            report(rows[:-1], counts)
        counts[-1]["hits"] = 101
        with self.assertRaises(ValueError):
            report(rows, counts)
