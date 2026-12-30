import math
import unittest

import dialog_word_finite_persistence as x


class FinitePersistence(unittest.TestCase):
    def test_finite_window_without_a_permanent_threshold(self):
        opts = (0.25, -0.02, -10.0, -0.45, 0.62, -0.3)
        self.assertLess(math.tanh(0.25 * 0.5 - 0.02), 0.5)
        self.assertEqual(x.floor_test(*opts, 32), 0.5)
        self.assertIsNone(x.floor_test(*opts, 4096))

    def test_require_the_second_trajectory_and_sign_assumptions(self):
        for m, b, r, low in (
            (1.0, 0.2, -4, -0.5),
            (-1, -0.1, -4, -0.5),
            (1, -0.2, 1, -0.5),
            (1, -0.1, -1, 0.1),
        ):
            self.assertIsNone(x.floor_test(m, b, r, 0.0, 0.7, low, 0))

    def test_floor_survives_direct_real_valued_iteration(self):
        for m, b in ((0.15, -0.1), (2.0, -0.3), (1.2, -0.1)):
            h, l = 0.68, -0.3

            def step(value, m=m, b=b):
                u = 1 / (1 + math.exp(8 * value + 0.4))
                return (1 - u) * value + u * math.tanh(m * value + b)

            for n in range(129):
                level = x.floor_test(m, b, -8, -0.4, 0.68, -0.3, n)
                if level is not None:
                    self.assertGreaterEqual(h, level)
                    self.assertLessEqual(l, 0)
                h, l = step(h), step(l)
