"""Synthetic controls for H75 trajectory and language audits."""

import csv
from decimal import Decimal
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h75_report as report


def config(arm):
    return dict(arm=arm, scale=1 if arm in "AB" else .25, threshold=0 if arm in "AB" else .125,
                early=12 if arm == "F" else 0, write=100 if arm in "AB" else 110)


def recall():
    for seed, (kind, delay), arm in product(report.SEEDS, report.CONDITIONS, report.ARMS):
        n = 120 if delay else 60
        ctrl = arm in "AB"
        yield dict(seed=seed, kind=kind, delay=delay, trials=n, pairs=n, distinct=n // 3,
                   kept=n - 30 + ctrl, corrected=n - 30 + ctrl, spared=n - 30 + ctrl,
                   all=n // 3 + (0 if ctrl else 3), h_rms=.05, s_rms=.01,
                   events=n * (44 + 4 * delay), **config(arm))


def books():
    for key, base in report.reference(report.MODELS).items():
        seed, book, passage = key
        for arm in report.ARMS:
            advantage = 0 if arm in "AB" else 1 if arm == "C" else 2
            nll = Decimal(str(base[report.BASE.index("learned")])) - Decimal(".01") * advantage
            yield dict(seed=seed, book=book, passage=passage, k=3, targets=128, nll=nll,
                       unique=7, **config(arm))


def source(rows, text=False):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, report.BOOKS if text else report.RECALL, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return SimpleNamespace(open=lambda **kwargs: io.StringIO(buf.getvalue()))


class TrajectoryTests(unittest.TestCase):
    def test_graph_thresholds_and_shared_passes(self):
        rows = report.read(source(recall()))
        self.assertEqual(len(rows), 300)
        row = rows[10101, "Mixed", 64, "C"]
        for field, value in (("all", 42), ("kept", 89), ("spared", 89), ("corrected", 89),
                             ("write", Decimal("110.00001")), ("write", Decimal("89.99999"))):
            with self.subTest(field=field):
                old = row[field]
                self.assertTrue(report.passes(rows, 10101, "CB"))
                row[field] = value
                self.assertFalse(report.passes(rows, 10101, "CB"))
                row[field] = old
        # Nine and eight successes separately leave only seven in common.
        for s, kind in [(10101, "Mixed"), (10102, "Periodic"), (10103, "Periodic")]:
            rows[s, kind, 64, "C"]["all"] -= 1
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            report.recall_report(rows)
            self.assertIn("C/B\t7/10\tfail", out.getvalue())
            rows[10101, "Mixed", 64, "C"]["all"] += 1
            report.recall_report(rows)
            self.assertIn("C/B\t8/10\tpass", out.getvalue())

    def test_bad_recall_cells(self):
        rows = list(recall())
        for mutation in (dict(trials=61), dict(pairs=1), dict(events=0), dict(distinct=-1),
                         dict(all=31), dict(kept=60, corrected=60, spared=60), dict(early=1),
                         dict(scale=1.1), dict(threshold=-1), dict(h_rms="nan"), dict(write="inf"),
                         dict(kind="Unknown"), dict(s_rms=1.81), dict(scale=.24), dict(write=111)):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                report.read(source([*rows[:2], dict(rows[2], **mutation), *rows[3:]]))
        for damaged in (rows[:-1], [*rows, rows[0]], [dict(rows[0], all=14), *rows[1:]]):
            with self.assertRaises(ValueError):
                report.read(source(damaged))
        for line in ("bad\theader\n", "\t".join(report.RECALL) + "\n10101\tA\n"):
            with self.assertRaises(ValueError):
                report.read(SimpleNamespace(open=lambda **kwargs: io.StringIO(line)))

    def test_book_identity_and_fixed_configuration(self):
        rows = list(books())
        for index, mutation in ((1, dict(unique=8)), (2, dict(targets=127)), (2, dict(early=1)),
                                (5, dict(early=129)), (5, dict(write=111)), (5, dict(k=4)),
                                (5, dict(nll=-1)), (5, dict(unique=65)), (5, dict(threshold=.5))):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                report.read(source([*rows[:index], dict(rows[index], **mutation), *rows[index+1:]], True), True)
        for row in rows[:2]:
            row["nll"] += Decimal("0.000000001")
        with self.assertRaisesRegex(ValueError, "H70-D"):
            report.read(source(rows, True), True)

    def test_cli_with_optional_books_and_exact_nll_threshold(self):
        data = list(books())
        data[4]["nll"] += Decimal("0.000000001")
        data[3]["write"] = 155
        files = {"recall": source(recall()), "books": source(data, True)}
        for names in (["recall"], ["recall", "books"]):
            with patch("sys.argv", ["report", *names]), patch.object(report, "Path", files.__getitem__), \
                    patch("sys.stdout", new_callable=io.StringIO) as out:
                report.main()
            text = out.getvalue()
            self.assertIn("Mixed\t64\tC\t1200", text)
            self.assertEqual("language" in text, len(names) == 2)
        self.assertIn("C/B\t4/4\tpass", text)
        self.assertIn("D/C\t3/4\tfail", text)
        self.assertIn("E/C\t3/4\tfail", text)
        self.assertIn("F/C\t4/4\tpass", text)


if __name__ == "__main__":
    unittest.main()
