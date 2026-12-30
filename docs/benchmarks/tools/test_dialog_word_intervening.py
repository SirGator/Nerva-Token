import unittest

import dialog_word_intervening as x


class Intervening(unittest.TestCase):
    def test_matched_duration_and_unmodified_probe(self):
        rows = list(x.distractors(16848))
        self.assertEqual(len(rows), 10080)
        for (n, kind, token), q, clock, line in rows:
            left, a, cut, right, generate, *extra = line.rstrip().split("\t")
            self.assertEqual((generate, cut), ("generate=2", "intact"))
            self.assertEqual(bytes.fromhex(left + right).decode(), q.prompt)
            self.assertEqual(clock, len(q.prompt) + 2 + n)
            if token:
                hex_id, b = extra[0].removeprefix("stimulus=").split("/")
                self.assertEqual(bytes.fromhex(hex_id).decode(), token)
                self.assertEqual(int(a) + 1 + int(b), n)
                self.assertEqual(int(a), {"early": 0, "middle": n // 2, "late": n - 1}[kind])
            elif kind == "onset":
                self.assertEqual((a, extra), ("0", [f"onset={n}"]))
            else:
                self.assertEqual((int(a), extra), (n, []))

    def test_free_prime_and_unseen_second_on_one_clock(self):
        rows = list(x.previous(16848))
        self.assertEqual(len(rows), 31680)
        train = {q.prompt[:2] for q in x.d.b.questions({"train": x.d.e.panel(16848)["train"]})}
        self.assertEqual(len(train), 18)
        for i, ((key, n, prime), q, tick, line) in enumerate(rows):
            self.assertEqual("carry" in line, key == "second")
            for word in q.prompt.split("?"):
                self.assertEqual(word in train, key == "prime")
            if key == "second":
                self.assertEqual(
                    rows[i - 1][:3], (("prime", n, prime), x.d.e.example(*prime.split("?")), 7)
                )
                self.assertIn("generate=2", rows[i - 1][-1])
                self.assertIn(f"onset={n}\t", line)
            self.assertEqual(tick, 7 if key in ("fresh", "prime") else 16 + n)

    def test_each_of_four_absent_letters_is_required(self):
        seed = 16848
        names = {g[0].prompt[:2] for g in x.d.e.panel(seed)["novel"]}
        scores = {k: set(names) for panel in x.EXPERIMENTS.values() for k, *_ in panel(seed)}
        word = min(names)
        letter = min(set(x.LETTERS) - set(word))
        scores[8, "early", letter].remove(word)
        scores[8, "quiet", ""].remove(word)
        counts = x.exposure(seed, scores)
        self.assertEqual(counts[8, "early", "other"], 11)
        self.assertEqual(counts[8, "early", "other-total"], 47)
        self.assertEqual(counts[8, "early", "any"], 11)
        self.assertEqual(counts[8, "early", "second"], 12)
        self.assertEqual(counts[8, "early", "second", "retained"], 11)
        self.assertEqual(counts[0, False, "total"], 18 * 12)
        self.assertEqual(counts[0, True, "all"], 12)
