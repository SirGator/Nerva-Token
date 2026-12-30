import unittest
from collections import Counter

import dialog_word_serial_digits as d


class DigitsTest(unittest.TestCase):
    def test_matched_mass(self):
        p = d.panel(d.SEEDS[0])
        train = {q for (q,) in p["train"]}
        self.assertEqual(len(train), 8000)
        self.assertFalse(train.intersection(q for (q,) in p["novel"]))
        for k in range(3):
            blocks = d.blocks(p, k)
            self.assertEqual(
                Counter(q for g in blocks for q in g), Counter(dict.fromkeys(train, 2))
            )
            self.assertEqual(Counter(len(set(g)) for g in blocks), {2: 800, 4: 3200})
            for order in d.ORDERS.values():
                differences = {
                    tuple(
                        idx
                        for idx, (u, v) in enumerate(zip(g[i].prompt, g[j].prompt, strict=True))
                        if u != v
                    )
                    for g in blocks
                    for i, j in zip(order[::2], order[1::2], strict=True)
                }
                self.assertEqual(differences, {(k, k + 1)})
        self.assertEqual(d.variations("1234", 0), ("1234", "2134", "6734", "7634"))
        self.assertEqual(d.variations("1611", 0), ("1611", "6111", "6111", "1611"))

    def test_empty_overlap_and_perfect_switches(self):
        for seed in d.SEEDS:
            panel = d.panel(seed)
            g = panel["novel"]
            outputs = {q.prompt: q.answer for (q,) in g}
            r = d.score(g, outputs)
            self.assertEqual(
                (r["sets"], r["correct"], r["switch"], r["repeats_n"]), (143, 2000, 2700, 992)
            )
            for k in range(4):
                self.assertEqual(
                    set(Counter(q.prompt[:k] + q.prompt[k + 1 :] for (q,) in g).values()), {2}
                )
            broken = d.score(g, {q.prompt: "0000." for (q,) in g})
            self.assertEqual(broken["unchanged"], 2700)
            self.assertEqual(broken["switch"], 0)

    def test_first_error_before_free_response_can_propagate(self):
        g = d.panel(d.SEEDS[0])["novel"]
        outputs = {q.prompt: q.answer for (q,) in g}
        results = d.score(g, outputs)
        self.assertEqual((results["distinct"], results["nontrivial"]), (1008, 141))
        # Sum 6 matches seed 17111 mod 5. The third digit is already
        # downstream of the error at the second, so it must be ignored.
        outputs.update({"0123?": "0033.", "3210?": "3?10.", "0114?": "0000."})
        results = d.score(g, outputs)
        self.assertEqual(results["first_error", 1], 2)
        self.assertEqual(results["source", 1, 0], 1)
        self.assertEqual(results["source", 1, -1], 1)
        self.assertEqual(results["first_error", 2], 0)
        self.assertEqual(results["nontrivial"], 139)

    def test_gates(self):
        good = [Counter(correct=1800, known=7600) for _ in range(4)]
        self.assertTrue(d.goals(good))
        self.assertFalse(d.goals(good[:3]))
        other = [Counter(correct=1600) for _ in range(4)]
        x = {"plain": good, "swap": good, "value": other}
        self.assertTrue(d.compare(x)[-1])
        other[0]["correct"] += 1
        self.assertFalse(d.compare(x)[-1])


if __name__ == "__main__":
    unittest.main()
