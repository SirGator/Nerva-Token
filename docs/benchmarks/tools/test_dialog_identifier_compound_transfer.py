import unittest

import dialog_identifier_compound_transfer as t


class FreeTransfer(unittest.TestCase):
    def test_exact_factors_need_every_mask(self):
        for bit, name in enumerate(t.GROUPS):
            labels = [(2, 1) if m & (1 << bit) else (3, 1) for m in range(16)]
            self.assertEqual(t.follows(labels), name)
            labels[9] = (8, 1)
            self.assertEqual(t.follows(labels), "mixed")
            labels[-1] = labels[0]
            self.assertEqual(t.follows(labels), "disrupted")
        self.assertEqual(t.follows([True] * 16), "stable")
        with self.assertRaises(ValueError):
            t.follows([True] * 15)

    def test_cuts_preserve_the_suffix_and_all_questions(self):
        panel = t.ref.items()
        lines = list(t.payload(panel))
        self.assertEqual(len(lines) * 16, 9216)
        for i, line in enumerate(lines):
            a, b, tail, wait = line.strip().split("\t")
            q = panel[i % 96]
            self.assertEqual(wait, "0")
            for text, prefix in [(a, "blank"), (b, t.PREFIXES[i // 288])]:
                self.assertEqual(
                    bytes.fromhex(text + tail).decode(), t.h.PREFIXES[prefix] + q.prompt
                )
            stage = t.WHEN[i // 96 % 3]
            left, right = t.split(q.prompt, stage)
            self.assertEqual(left + right, q.prompt)
            self.assertEqual(right.encode().hex(), tail)
        with self.assertRaises(ValueError):
            t.split("hello", "other")


if __name__ == "__main__":
    unittest.main()
