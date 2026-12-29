import unittest

import dialog_word_transfer_cells as q


class CellTransferTest(unittest.TestCase):
    def test_exact_group_and_indistinguishable_endpoints(self):
        for i, k in enumerate(q.BITS):
            table = [int(bool(mask & (1 << i))) for mask in q.MASKS]
            x = q.classify(table, 0, 1)
            self.assertEqual((x["paired"], x["only_" + k], x[k]), (1, 1, 1))
            self.assertEqual((x["inconsistent"], x["overlap"]), (0, 0))
            self.assertEqual(sum(x[j] for j in q.BITS), 1)
        self.assertEqual(q.classify([0] * 16, 0, 1)["paired"], 0)
        with self.assertRaises(ValueError):
            q.classify([0] * 15, 0, 1)
        with self.assertRaises(ValueError):
            q.classify([0] * 16, 0, 0)

    def test_two_switches_with_competing_answer_can_violate_order(self):
        table = [2] * 16
        table[0] = table[13] = table[14] = 0
        table[1] = table[2] = table[15] = 1
        x = q.classify(table, 0, 1)
        self.assertEqual((x["inputs"], x["core"], x["overlap"], x["inconsistent"]), (1, 1, 1, 1))
        self.assertFalse(any(x["only_" + k] for k in q.BITS))

    def test_counts_and_unchanged_continuation(self):
        seed = 16530
        rows = list(q.probes(seed))
        self.assertEqual(len(rows), 96 * 2 * 4)
        self.assertEqual(len(set(q.requests(seed, 2).splitlines())), len(rows))
        for _, kind, _, a, b, c in rows:
            self.assertEqual(len(a), len(b))
            self.assertNotEqual(a, b)
            self.assertTrue(c.endswith("?"))
            self.assertEqual((a + c).split()[1], (a + c).split()[-1][:-1])
            self.assertEqual(
                q.m.relation(a.split()[1], b.split()[1]), "order" if kind == "end" else "changes"
            )

    def test_bad_mask_order_rejected_before_decode(self):
        train, _ = q.m.words(16530)
        code = q.t.Code(q.z.ALPHABET, 31, {q.h.hint(k, k, i) for k in train for i in q.z.CATEGORY})
        _, _, _, a, _, c = next(q.probes(16530))
        wrong = f"{len(code.encode(a + c)) + 2}\t1" + "\t0" * len(code.vocab)
        with self.assertRaisesRegex(ValueError, "unaligned intervention"):
            q.pack([wrong], 16530, 1, 2, code)
