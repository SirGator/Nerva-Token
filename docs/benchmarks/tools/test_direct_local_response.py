"""Controls for the paired gain and threshold experiment."""
import unittest

import direct_local_response as response


class Response(unittest.TestCase):
    def test_select_gain_on_validation_and_prefer_low_threshold(self):
        ref = response.REFERENCE
        data = {ref: {(11, 5): 5., (12, 5): 6.}}
        for arm in ((.125, .008), (2., 0.), (1.25, 0.)):
            data[arm] = {(11, 5): 3., (12, 5): 5.}
        choice, deltas = response.choose(data, [11, 12], [5])
        self.assertEqual(choice, (1.25, 0.))
        self.assertEqual(deltas, [2., 1.])
        self.assertFalse(set(response.plan(None)[1]) & set(response.plan(choice)[1]))
        for bad in (ref, (2., .1)):
            with self.assertRaises(ValueError):
                response.plan(bad)

    def test_nonzero_activation_is_converted_before_fp32_rounding(self):
        for gain in (.125, .5, 1.25, 2.):
            self.assertEqual(response.threshold(gain, 0.), .5 + 2.**-24)
            points = [response.threshold(gain, x) for x in (0., .008, .032, .125)]
            self.assertTrue(all(x < y for x, y in zip(points, points[1:])))
        self.assertAlmostEqual(response.threshold(2., .125), .56217650)

    def test_wiring_and_cold_strength_are_paired(self):
        history = {(7, 136): [(1, 299, 2, 0)]}
        a = dict(seed="7", receiver="136", variant="0", contacts="32081:299:0")
        b = dict(a, variant="1")
        response.check_contacts([a, b], history, [0, 1])
        for rows in ([a], [a, a], [a, b, b], [a, dict(b, contacts="32081:300:0")],
                     [a, dict(b, contacts="32081:299:.01")], [a, dict(b, contacts="32001:299:0")]):
            with self.assertRaises(ValueError):
                response.check_contacts(rows, history, [0, 1])
