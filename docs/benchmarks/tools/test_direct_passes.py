"""Audit the duration study without a device or corpus."""
import unittest
from direct_passes import BASE, PLANS, ROOT, TEST, plan, stages, steps, validate
from direct_data import read


class PassesTests(unittest.TestCase):
    def setUp(self):
        rows = read(ROOT / "direct-library-validation" / "results.tsv")
        self.base = [dict(passes="1", batch="4", **row) for row in rows
                     if row["strategy"] == "interleaved" and row["seed"] == "14801"]

    def audit(self, rows):
        validate(rows, [BASE], [14801], False)

    def test_existing_schedule_is_the_reference(self):
        self.audit(self.base)
        self.assertEqual(steps(1, 4), [0, 1024, 2048, 4096])
        self.assertEqual(steps(12, 16), list(range(0, 12289, 1024)))

    def test_invalid_budget_or_missing_phase_is_rejected(self):
        for key, wrong in (("train_targets", "65536"), ("phase", "Development"), ("batch", "16"),
                           ("stage", "test"), ("sha256", "0"*64), ("nll", "nan")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.audit(self.base[:-1] + [dict(self.base[-1], **{key: wrong})])
        with self.assertRaises(ValueError):
            self.audit(self.base[:-1])

    def test_held_books_are_only_used_at_the_final_step(self):
        for config in PLANS:
            self.assertEqual(plan(config)[0], tuple(dict.fromkeys((BASE, config))))
            self.assertTrue(all(b not in TEST for _, _, b in stages(config, False)))
            held = [(phase, n, b) for phase, n, b in stages(config, True) if b in TEST]
            self.assertEqual(held, [(s, steps(*config)[-1], b) for s in ("test", "no-write") for b in TEST])


if __name__ == "__main__":
    unittest.main()
