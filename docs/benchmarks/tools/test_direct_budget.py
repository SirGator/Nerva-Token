"""Contract checks for the direct seed budget experiment, without training."""
from itertools import product
import unittest

from direct_budget import ARMS, DATA, SEEDS, STAGES, audit, decision


def fixture():
    """Synthetic rows with a complete trial grid and no treatment difference."""
    for seed, data, arm in product(SEEDS, DATA, ARMS):
        ceiling, bias, n = ARMS[arm]
        for stage, updates, phase in STAGES:
            stories = data == "stories"
            sequences = 64 if stage == "validation" else (128 if stories else 256)
            yield dict(
                seed=str(seed), data=data, arm=arm, ceiling=str(ceiling), bias=bias,
                neurons=str(n), degree="16", synapses=str(n * 16), visits=str(n * 64),
                parameters=str(n * 16 + (n + 1 if bias == "cell" else 2)),
                gain="1", temperature="0.125", lr="0.004", stage=stage, phase=phase,
                updates=str(updates), train_targets=str(updates * 88), scored=str(22 * sequences),
                nll="4.25", hits="50", pairs="10" if stories else "NA",
                verbs="20" if stories else "NA", positive="11" if stories else "NA",
                margin="0.125" if stories else "NA", rms="0.1" if stories else "NA",
                free_pairs="8" if stories and stage == "test" else "NA",
                elapsed_seconds="1.5", train_seconds="1", peak_rss_kib="6000",
            )


class DirectBudgetTest(unittest.TestCase):
    def test_requires_full_schedule_for_each_seed_and_arm(self):
        rows = list(fixture())
        self.assertEqual(len(audit(rows)), 30)
        for broken in (rows[:-1], rows[6:], rows + [rows[-1]], rows[::-1]):
            with self.assertRaises(ValueError):
                audit(broken)

    def test_rejects_mismatched_budget_scores_and_costs(self):
        for key, value in (("bias", "cell"), ("degree", "8"), ("parameters", "16003"),
                           ("visits", "63999"), ("train_targets", "1"), ("phase", "FineTuning"),
                           ("nll", "nan"), ("pairs", "11"), ("scored", "1407"),
                           ("free_pairs", "2"), ("elapsed_seconds", "-1"), ("rms", "inf")):
            with self.subTest(key=key):
                rows = list(fixture())
                rows[0][key] = value
                with self.assertRaises(ValueError):
                    audit(rows)

    def test_equal_width_arms_must_agree_before_training(self):
        rows = list(fixture())
        next(r for r in rows if r["arm"] == "narrow")["nll"] = "4.26"
        with self.assertRaisesRegex(ValueError, "initialization"):
            audit(rows)

    def test_four_starts_and_inclusive_thresholds_in_both_directions(self):
        test = audit(fixture())
        for data, key, better, worse, short in (
                ("stories", "pairs", "18", "2", "17"),
                ("books", "nll", "4.230000000", "4.270000000", "4.230000001")):
            for i, seed in enumerate(SEEDS):
                test[seed, data, "cell"][key] = better if i < 3 else short
            self.assertEqual(decision(test, data), (3, 0, "inconclusive"))
            test[SEEDS[3], data, "cell"][key] = better
            self.assertEqual(decision(test, data), (4, 0, "cell"))
            for seed in SEEDS[:4]:
                test[seed, data, "cell"][key] = worse
            self.assertEqual(decision(test, data), (0, 4, "shared"))


if __name__ == "__main__":
    unittest.main()
