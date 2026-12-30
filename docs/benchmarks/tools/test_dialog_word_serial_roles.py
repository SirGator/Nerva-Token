import unittest

import dialog_word_serial_roles as a


class RoleLearningTest(unittest.TestCase):
    def test_same_targets_in_both_arrangements(self):
        group = a.x.block("ABC", "EBA", "late")
        for key, order in a.ORDERS.items():
            for i, j in zip(order[::2], order[1::2], strict=True):
                x, y = group[i], group[j]
                self.assertNotEqual(x.answer, y.answer)
                self.assertEqual(x.prompt[:-1] == y.prompt[:-1], key == "cue")
                self.assertEqual(x.prompt[-1] == y.prompt[-1], key == "order")
        self.assertEqual(a.mass(group * 6), 24)
        self.assertRaises(ValueError, a.mass, tuple(reversed(group)) * 6)

    def test_separate_compares_the_same_per_row_alternatives(self):
        for p, q in (("ABC", "EBA"), ("ABC", "BAD"), ("ABC", "DEF")):
            group = a.x.block(p, q, "late")
            rivals = []
            for order in a.ORDERS.values():
                by = {}
                for i, j in zip(order[::2], order[1::2], strict=True):
                    by[i] = group[j].answer
                    by[j] = group[i].answer
                rivals.append(by)
            self.assertEqual(*rivals)

    def test_verified_equal_exposure(self):
        _, batches = a.t.direct(17035)
        weights = list(map(a.mass, batches))
        self.assertEqual(sum(weights), 144000)
        n = len(batches)
        record = {"update": str(n), "targets": str(n * 96), "interval_mass": str(n * 96 + 144000)}
        a.validate_mass([record], weights)
        self.assertRaises(ValueError, a.validate_mass, [{**record, "interval_mass": 0}], weights)
        for arm in a.ARMS:
            baseline = a.t.settings(17035, "feedback")
            self.assertEqual(a.settings(17035, arm)[: len(baseline)], baseline)

    def test_both_controls_required(self):
        def rows(scores):
            return [{"complete": s, "known": 1416} for s in scores]

        by = {
            "cue-separate": rows([885] * 4),
            "order-separate": rows([708] * 4),
            "feedback": rows([100, 885, 885, 885]),
        }
        absolute, order, control = a.decision(by)
        self.assertTrue(absolute and order[1])
        self.assertFalse(control[1])


if __name__ == "__main__":
    unittest.main()
