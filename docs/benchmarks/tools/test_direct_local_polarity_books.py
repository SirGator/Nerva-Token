"""The local E/I comparison is a crossed intervention on source identities."""
from itertools import product
from pathlib import Path
import math
import unittest

from direct_local_polarity_books import ARMS, CROSS, ROOT, SEEDS, STEPS, TEST, effects, lib, parse_contacts, uniform_validation_nll, validate


class PolarityBooksTests(unittest.TestCase):
    def test_partition_and_contrasts(self):
        self.assertEqual(len(set(ARMS)), 7)
        self.assertEqual(len(SEEDS), 8)
        self.assertTrue(set(TEST).isdisjoint((135, 205, 2376, 2680) + lib.TRAIN + lib.VALID + lib.TEST))
        self.assertEqual(ROOT.parent, Path(__file__).resolve().parents[1])
        result = effects(dict(both=2., excitatory=4., inhibitory=5., neither=6., late=9., zero=7., fixed=8.))
        self.assertEqual(result["E"], 2.5)
        self.assertEqual(result["I"], 1.5)
        self.assertEqual(result["joint"], 1.)
        self.assertEqual(result["early"], 2.)
        self.assertEqual(result["plan"], 3.)
        self.assertEqual(result["init"], 1.)
        self.assertEqual(result["vs-neither"], result["E"]+result["I"])

    def test_duplicate_sources_and_parameter_leaks(self):
        for arm in [*CROSS, "zero", "late"]:
            self.assertEqual(parse_contacts(dict(arm=arm, contacts="3:270:0,4:274:0")), {3:270, 4:274})
            for bad in ["3:270:0,4:270:0", "3:270:0,3:280:0", "3:270:0.01", "3:269:0"]:
                with self.subTest(arm=arm, bad=bad), self.assertRaises(ValueError):
                    parse_contacts(dict(arm=arm, contacts=bad))
        with self.assertRaises(ValueError):
            parse_contacts(dict(arm="fixed", contacts="3:270:0"))

    def test_validation_loss_matches_float32_accumulation(self):
        self.assertAlmostEqual(uniform_validation_nll(), 4.905670643, places=9)

    def test_late_has_no_prefix_or_grown_cells(self):
        stages = [("validation", k, b) for k,b in product(STEPS, lib.VALID)]
        stages += [(p, 1024, b) for p,b in product(("test", "no-write"), TEST)]
        def row(a, p, k, b):
            return dict(arm=a, seed=16418, stage=p, book=b, cells=526, k=2, scale="loop",
                        phase="Development" if k<=256 else "Consolidation" if k<=512 else "FineTuning",
                        strategy="interleaved", unique=16384, updates=k, train_targets=(k-80*(a=="late"))*352,
                        local_steps=80*(a in CROSS), growth_seconds=0, edges=31891 if a in CROSS else 32000,
                        train_seconds=k-80*(a not in ("fixed", "zero")), elapsed_seconds=1200,
                        nll=uniform_validation_nll(), hits=0, scored=5632 if p=="validation" else 11264, samples=1,
                        peak_rss_kib=1, sampled_peak_mib=1, backend="cuda", model_bytes=1, sha256="ab"*32)
        rows = [row(a, *stamp) for a, stamp in product(ARMS, stages)]
        def check(data):
            return validate(data, [16418], {16418:{"edges":31891}})
        check(rows)
        i = ARMS.index("late") * len(stages)
        for key, wrong in [("train_targets", 28160), ("local_steps", 80), ("edges", 31891), ("nll", 4.), ("nll", math.log(135))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(rows[:i]+[dict(rows[i], **{key: wrong})]+rows[i+1:])


if __name__ == "__main__":
    unittest.main()
