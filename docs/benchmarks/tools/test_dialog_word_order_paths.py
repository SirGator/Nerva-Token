import unittest

import dialog_word_kinetics as g
import dialog_word_order_paths as p


class KineticsTest(unittest.TestCase):
    def test_equal_budgets(self):
        ref = {}
        for arm, (recurrent, inp, bias, ticks) in g.ARMS.items():
            seq, opts, code, idx = g.prepare(16530, arm)
            same = (seq, code.vocab, idx)
            self.assertEqual(ref.setdefault("plan", same), same)
            pos = opts.index("--cell-gate") + 1
            self.assertEqual(list(map(float, opts[pos : pos + 3])), [recurrent, inp, bias])
            seed, n, k, _ = p.settings({"settings": opts, "vocab": code.vocab, "seed": 16530})
            self.assertEqual((seed, n, n + k), (16530, ticks, 3))
            if arm == "default":
                self.assertEqual(opts, g.m.prepare(seed, "mix")[1])

    def test_same_query_and_positions(self):
        seen, test = p.m.words(16530)
        qs = p.known(16530)
        self.assertEqual(len({q.prompt for q in qs}), 576)
        self.assertEqual(len(list(p.distances(16530, 2))), 1152)
        self.assertEqual(len(list(p.cuts(16530))), 1536)
        for group in (seen, test):
            for a in group:
                aa, b, c, d = p.alternatives(a, group)
                self.assertEqual(a, aa)
                self.assertEqual([p.m.x.distance(a, r) for r in (b, c, d)], [(0, 1), (1, 2), (2,)])
                self.assertEqual([p.m.bag(a) == p.m.bag(r) for r in (b, c, d)], [True, True, False])
        for kind, stage, a, b, n in p.distances(16530, 2):
            self.assertIn(kind, p.MODES[1:])
            if stage == "decision":
                self.assertEqual(a.split(". ")[1], b.split(". ")[1])
                self.assertEqual(n, 2)
            else:
                self.assertEqual(n, 0)

    def test_packed_records_validate_timing_and_identity(self):
        _, _, code, _ = g.prepare(16530, "default")
        kinds = [67, 32, 67, 3801]
        rows = [
            f"{len(code.encode(a)) + wait}\t67 0\t32 0\t67 0\t3801 0\n"
            for _, _, a, _, wait in p.distances(16530, 2)
        ]
        self.assertEqual(len(p.pack_d(rows, 16530, 2, 1, code, kinds)), 1152 * p.D.size)
        with self.assertRaises(ValueError):
            p.pack_d(rows[:-1], 16530, 2, 1, code, kinds)
        with self.assertRaises(ValueError):
            p.pack_d(rows, 16530, 2, 2, code, kinds)
        rows = [f"{len(code.encode(a + b)) + 2}" + ("\t0" * 67) for _, _, _, a, b in p.cuts(16530)]
        self.assertEqual(len(p.pack_l(rows, 16530, 2, 1, code)), 1536 * p.L.size)
        with self.assertRaises(ValueError):
            p.pack_l(rows, 16530, 1, 1, code)
        with self.assertRaises(ValueError):
            p.pack_l([rows[0] + "\tnan"] + rows[1:], 16530, 2, 1, code)
        with self.assertRaises(ValueError):
            p.unpack({"inputs": p.w.sha("a")}, p.D, "b")
