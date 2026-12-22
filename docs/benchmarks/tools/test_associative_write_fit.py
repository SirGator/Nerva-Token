import tempfile
import unittest
from pathlib import Path

from associative_write_fit import score_rows


class AssociativeWriteFitTests(unittest.TestCase):
    def test_requires_distinct_documents_and_finite_results(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "scores.tsv"
            rows = (
                'document\tsplit\tmix\tfast\tslow\tpredictions\tcorrect\tloss\n'
                '"pg514.txt"\tvalidation\t0.15\t-\t0.9\t96\t24\t3.0\n'
                '"pg55.txt"\ttest\t0.15\t-\t0.9\t96\t24\t3.1\n'
                '"pg16.txt"\ttest\t0.15\t-\t0.9\t192\t48\t3.2\n'
            )
            path.write_text(rows)
            self.assertEqual(score_rows(path)["test", "pg16.txt"], (192, 48, 3.2, 0.9))
            path.write_text(rows.replace("3.2", "nan"))
            with self.assertRaisesRegex(ValueError, "invalid scores"):
                score_rows(path)
            path.write_text(rows.replace("pg16.txt", "pg55.txt"))
            with self.assertRaisesRegex(ValueError, "invalid scores"):
                score_rows(path)


if __name__ == "__main__":
    unittest.main()
