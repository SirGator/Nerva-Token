import tempfile
import unittest
from pathlib import Path

from prose_blind_review import FIELDS, cases_from, score
from prose_update_budget import write_table


class BlindReview(unittest.TestCase):
    def test_scoring_maps_blind_sides_back_to_models(self):
        with tempfile.TemporaryDirectory() as work:
            pairs = Path(work) / "pairs.tsv"
            review = Path(work) / "review.tsv"
            write_table(pairs, ("model", "ebook", "target_offset", "prompt", "continuation"), [
                (model, "55", offset, repr("prompt "), repr(model + " model's text"))
                for offset in (10, 20, 30)
                for model in ("nerva", "transformer")
            ])
            cases = cases_from(pairs, 17)
            self.assertEqual(cases, cases_from(pairs, 17))
            self.assertEqual({models[0] for _, models in cases.values()}, {"nerva", "transformer"})
            rows = []
            for case, (texts, models) in cases.items():
                scores = [value for model in models for value in (("2", "1") if model == "nerva"
                                                                  else ("0", "1"))]
                rows.append((case, *texts, *scores))
            write_table(review, FIELDS, rows)
            self.assertEqual(score(review, cases)["paired"], {
                "readability": {"nerva": 3, "transformer": 0, "tie": 0},
                "coherence": {"nerva": 0, "transformer": 0, "tie": 3},
            })

            write_table(review, FIELDS, rows[:-1])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                score(review, cases)

            original = rows[0]
            rows[0] = (*original[:2], "changed text", *original[3:])
            write_table(review, FIELDS, rows)
            with self.assertRaisesRegex(ValueError, "text changed"):
                score(review, cases)

    def test_stratified_selection_is_reproducible_and_balanced(self):
        with tempfile.TemporaryDirectory() as work:
            pairs = Path(work) / "pairs.tsv"
            write_table(pairs, ("model", "ebook", "target_offset", "prompt", "continuation"), [
                (model, book, offset, repr(f"{book} prompt {offset}"), repr(model))
                for book in ("16", "55")
                for offset in range(6)
                for model in ("nerva", "transformer")
            ])
            cases = cases_from(pairs, 41, sample_per_book=2, selection_seed=243)
            self.assertEqual(cases, cases_from(pairs, 41, sample_per_book=2, selection_seed=243))
            for book in ("16", "55"):
                self.assertEqual(sum(texts[0].startswith(f"'{book} ") for texts, _ in cases.values()), 2)
            with self.assertRaisesRegex(ValueError, "fewer than"):
                cases_from(pairs, 41, sample_per_book=7)
