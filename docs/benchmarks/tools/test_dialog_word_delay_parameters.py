import unittest
from itertools import product

import dialog_word_delay_parameters as x


class ReceptorParameters(unittest.TestCase):
    def test_only_cell_options_change(self):
        for name, kind in product(x.PLANS, x.SETUPS):
            old, seq, args = x.t.plan(16530, name)
            groups, rows, opts = x.plan(16530, f"{name}-{kind}")
            self.assertEqual(groups, old)
            self.assertEqual(seq, rows)
            gate = args.index("--cell-gate") + 1
            self.assertEqual(args[:gate], opts[:gate])
            self.assertEqual(args[gate + 2 :], opts[gate + 2 : len(args)])
            shared, r, a, extra = x.SETUPS[kind]
            self.assertEqual(opts[gate : gate + 2], [r, a])
            self.assertEqual(
                opts[len(args) :], (["--shared-input", shared] if shared else []) + extra
            )
            if kind == "learn":
                self.assertEqual(args, opts)
