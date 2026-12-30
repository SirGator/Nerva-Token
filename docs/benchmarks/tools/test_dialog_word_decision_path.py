import unittest

import dialog_word_decision_path as d


class DecisionPath(unittest.TestCase):
    def test_strict_winner_implies_bidirectional_switches(self):
        for bit in d.BITS:
            response = [7 if i & bit else 4 for i in range(16)]
            switches, winner, minimal = d.classify(response, response, 4, 7)
            self.assertEqual(switches, {i for i in range(16) if i & bit})
            self.assertEqual(winner, bit)
            self.assertEqual(minimal, (bit,))
            self.assertFalse(d.nonmonotone(switches))
            bad = response.copy()
            bad[0] = 6
            self.assertIsNone(d.classify(response, bad, 4, 7))
            bad = response.copy()
            bad[15] = 6
            self.assertIsNone(d.classify(bad, response, 4, 7))

    def test_joint_effects_and_outsiders_are_kept_separate(self):
        # Majority of the first three groups. No single group suffices.
        response = [7 if (i & 7).bit_count() >= 2 else 4 for i in range(16)]
        switches, winner, minimal = d.classify(response, response, 4, 7)
        self.assertEqual((winner, minimal), (0, (3, 5, 6)))
        self.assertFalse(d.nonmonotone(switches))
        # One outside token only on the complementary intervention
        # of the other question vetoes joint transfer by mask 11.
        b = response.copy()
        b[15 - 11] = 8
        self.assertEqual(b[4], 8)
        altered, winner, minimal = d.classify(response, b, 4, 7)
        self.assertEqual(altered, switches - {11})
        self.assertEqual((winner, minimal), (0, (3, 5, 6)))
        self.assertTrue(d.nonmonotone(altered))
        with self.assertRaises(ValueError):
            d.classify(response, b[:15], 4, 7)
        with self.assertRaises(ValueError):
            d.classify(response, b, 4, 4)

    def test_identical_timelines_for_all_five_cuts(self):
        seed = 16768
        _, _, code, _ = d.p.m.prepare(seed, "changes")
        events = list(d.trials(seed, code))
        self.assertEqual(len(events), 1920)
        by = {}
        for step, animal, q, clock, t, line in events:
            a, b, tail, wait, *gaps = line.rstrip("\n").split("\t")
            key = (animal, q, clock)
            self.assertEqual(
                by.setdefault(key, (a + tail, b + tail, gaps, wait, t)),
                (a + tail, b + tail, gaps, wait, t),
            )
            self.assertEqual(len(code.encode(bytes.fromhex(tail).decode())), 27 - step)
            self.assertEqual((len(gaps), t), (0, 29) if clock == "natural" else (2, 30))
        endpoint = {x[-1] for x in events if x[0] in (23, 27)}
        original = {x[-1].removesuffix("\tsingle\n") + "\n" for x in d.d.trials(seed, code, False)}
        self.assertEqual(endpoint, original)
        self.assertEqual((len(by), len(endpoint)), (384, 768))
