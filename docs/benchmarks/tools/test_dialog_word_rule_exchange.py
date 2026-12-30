import unittest
from collections import Counter

import dialog_word_rule_exchange as e


class RoleExchange(unittest.TestCase):
    def test_control_questions_use_only_practiced_corners(self):
        for seed in e.l.SEEDS:
            trials = list(e.cases(seed))
            self.assertEqual(len(trials), 192)
            self.assertEqual(
                Counter((a, b) for a, b, *_ in trials),
                Counter({(a, b): 48 for a in ("verb", "rank") for b in (True, False)}),
            )
            self.assertEqual(len(set(trials)), 192)
            common = {
                q for part, _, k, _, _, q in e.l.contexts(seed) if part == "novel" and k == "common"
            }
            for axis, same, words, left, right in trials:
                self.assertIn(right, common)
                self.assertNotIn(left, common)
                self.assertEqual(left.answer == right.answer, same)
                self.assertIn(left.answer, [w + "." for w in words])
                self.assertEqual(
                    [
                        i
                        for i, (a, b) in enumerate(
                            zip(left.prompt.split(), right.prompt.split(), strict=True)
                        )
                        if a != b
                    ],
                    [0 if axis == "verb" else 2],
                )
            self.assertEqual(len(list(e.payload(seed))), 768)
        with self.assertRaises(ValueError):
            list(e.alternatives(0, 0))

    def test_same_content_after_each_intervention(self):
        for seed in e.l.SEEDS:
            code, _ = e.l.vocabulary(e.l.batches(seed, "cycle", 16))
            for axis, same, _, q, other in e.cases(seed):
                for t in e.TIMES:
                    a, b = e.cut(q, t), e.cut(other, t)
                    suffix = q.prompt[len(a) :]
                    self.assertEqual(other.prompt, b + suffix)
                    for text, part in ((q.prompt, a), (other.prompt, b)):
                        self.assertEqual(code.encode(text), code.encode(part) + code.encode(suffix))
                        self.assertEqual(t, 2 * len(code.encode(part)) + int(t == 27))

    def test_strict_causal_attribution(self):
        x, y = (2, 1), (3, 1)
        for i, k in enumerate(e.GROUPS):
            z = [y if mask & (1 << i) else x for mask in range(16)]
            self.assertEqual(e.follows(z), k)
            self.assertEqual(e.tally(True, y, y, z)["select", k], 1)
            self.assertEqual(e.tally(False, x, y, z)["select", k], 1)
            self.assertEqual(e.tally(True, x, x, z)["eligible"], 0)
            z[9] = (y[0], 8)
            self.assertEqual(e.follows(z), "mixed")
        self.assertEqual(e.follows([x] * 16), "stable")
        self.assertEqual(e.follows([x] + [y] * 14 + [x]), "disrupted")
        with self.assertRaises(ValueError):
            e.follows([y] * 15)

    def test_cover_needs_both_roles_and_every_complement(self):
        # Three-way majority. Any two of the voters suffice, none does alone.
        replies = [int((i & 7).bit_count() >= 2) for i in range(16)]
        self.assertEqual(e.follows(replies), "mixed")
        for group in range(1, 16):
            self.assertEqual(e.sufficient(replies, group), (group & 7).bit_count() >= 2)
            self.assertEqual(e.irreducible(replies, group), group in (3, 5, 6))
            self.assertEqual(e.irreducible([i & 2 for i in range(16)], group), group == 2)
        for mask in (4, 8, 12, 3, 7, 11):
            noisy = replies.copy()
            noisy[mask] = 2
            self.assertFalse(e.sufficient(noisy, 3))
        self.assertFalse(e.sufficient([1] * 16, 3))
        for group in (0, 16):
            with self.assertRaises(ValueError):
                e.sufficient(replies, group)

    def test_masks_and_decoded_tokens_are_checked(self):
        code, _ = e.l.vocabulary(e.l.batches(16530, "cycle", 16))
        ids = code.encode("Haus.")
        lines = [f"27\t{mask}\tlength\t13\t2\t486175732e\t{ids[0]},{ids[1]}" for mask in range(16)]
        self.assertEqual(len(e.pack(lines, 1, code)), 32)
        for damaged in (
            lines[:-1],
            list(reversed(lines)),
            [lines[0].replace("4861", "0061")] + lines[1:],
        ):
            with self.assertRaises(ValueError):
                e.pack(damaged, 1, code)
