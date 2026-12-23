"""Check the gate probe's audit before any comparison is published."""

import unittest

from address_gate_study import GATE_COLUMNS, gate_rows


class AddressGateStudyTests(unittest.TestCase):
    def test_requires_fixed_reference_and_bounded_learned_gate(self):
        key = ("37", "separate", "test-held-out-orders", "256")
        fixed = {key: dict.fromkeys(GATE_COLUMNS, "0.899999976")}
        learned = {key: dict(zip(GATE_COLUMNS, ("0.99", "0.15", "0.1")))}
        row, = gate_rows(fixed, learned)
        self.assertEqual(row[-3:], (0.99, 0.15, 0.1))
        learned[key][GATE_COLUMNS[0]] = "nan"
        with self.assertRaisesRegex(ValueError, "invalid learned"):
            list(gate_rows(fixed, learned))
        fixed[key][GATE_COLUMNS[0]] = "0.91"
        with self.assertRaisesRegex(ValueError, "fixed gate changed"):
            list(gate_rows(fixed, learned))
