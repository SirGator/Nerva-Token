"""Verify the paired needle score uses both counterfactual records."""

from itertools import product
from io import StringIO
import unittest

from paired_needle_report import HEADER, compare_readouts, report, write_gate_report, write_gate_summary, write_state_report, write_state_summary
from paired_needle_report import write_target_losses


class NeedleReportTests(unittest.TestCase):
    def test_requires_both_words_and_reuses_them_at_both_distances(self):
        rows = ["\t".join(HEADER)]
        for case, length, needle, candidate in product(range(6), (0, 32, 240), ("red", "blue"), ("red", "blue")):
            loss = 1.0 if needle == candidate else 2.0
            rows.append(f'"pg55.txt"\t{case}\t{length}\t"{needle}"\t"{candidate}"\t{loss}\t2.0')
        results = list(report("\n".join(rows)))
        target_losses = StringIO()
        write_target_losses(target_losses, {"active": "\n".join(rows)})
        self.assertIn("active\tpg55.txt\t32\tnerva\t12\t1.000000000", target_losses.getvalue())
        self.assertIn("active\tpg55.txt\t32\ttransformer\t12\t2.000000000", target_losses.getvalue())
        gate_row = '"pg55.txt"\t0\t32\t"red"\t0.5\t16.0'
        state_row = '"pg55.txt"\t0\t32\t"red"\t1.25'
        log_with_gate = "\n".join([
            *rows[:2], "needle_gate\t" + gate_row, "needle_state\t" + state_row,
            "needle_key_overlap\t" + state_row, *rows[2:]
        ])
        self.assertEqual(list(report(log_with_gate)), results)
        gate_report = StringIO()
        write_gate_report(gate_report, log_with_gate)
        self.assertEqual(gate_report.getvalue().splitlines()[1:], [gate_row])
        state_report = StringIO()
        write_state_report(state_report, log_with_gate)
        self.assertEqual(state_report.getvalue().splitlines()[1:], [state_row])
        states = [
            f'needle_state\t"pg55.txt"\t{case}\t{length}\t"{needle}"\t1.25'
            for case, length, needle in product(range(6), (0, 32, 240), ("red", "blue"))
        ]
        state_summary = StringIO()
        write_state_summary(state_summary, "\n".join([*rows, *states]))
        self.assertIn("pg55.txt\t32\t12\t1.250000000\t1.250000000\t1.250000000",
                      state_summary.getvalue())
        with self.assertRaisesRegex(ValueError, "did not cover"):
            write_state_summary(StringIO(), "\n".join([*rows, *states[:-1]]))
        with self.assertRaisesRegex(ValueError, "nonzero state"):
            write_state_summary(StringIO(), "\n".join([*rows, *states]), require_empty=True)
        self.assertEqual(results[0][1], 0)
        self.assertEqual(results[0][3:], (6, 12, 6, 0, "+1.000000000"))
        self.assertEqual(results[1][3:], (6, 0, 0, 12, "+0.000000000"))
        with self.assertRaisesRegex(ValueError, "missing counterfactual"):
            list(report("\n".join(rows[:-1])))
        reference = "\n".join(rows)
        changed = reference.replace("\t2.0\n", "\t2.1\n", 1)
        with self.assertRaisesRegex(ValueError, "different Transformer scores"):
            list(compare_readouts({"backbone": reference, "memory": changed}))

    def test_gate_summary_compares_needle_and_per_position_filler_strength(self):
        rows = [
            'needle_gate\t"pg55.txt"\t0\t0\t"blue"\t0.5\t0.0',
            'needle_gate\t"pg55.txt"\t0\t32\t"red"\t0.75\t16.0',
            'needle_gate\t"pg55.txt"\t0\t32\t"blue"\t0.5\t8.0',
        ]
        result = StringIO()
        write_gate_summary(result, "\n".join(rows))
        self.assertEqual(result.getvalue().splitlines()[1:], [
            "pg55.txt\t0\t1\t0.500000000\tNA\tNA",
            "pg55.txt\t32\t2\t0.625000000\t0.375000000\t+0.250000000",
        ])
        with self.assertRaisesRegex(ValueError, "duplicate or invalid"):
            write_gate_summary(StringIO(), "\n".join([*rows, rows[-1]]))

    def test_residual_cancels_the_fixed_word_preference(self):
        from paired_needle_report import ablation_residual

        active, baseline = ["\t".join(HEADER)], ["\t".join(HEADER)]
        for case, length, needle, candidate in product(range(6), (0, 32, 240), ("red", "blue"), ("red", "blue")):
            prefix = f'"pg55.txt"\t{case}\t{length}\t"{needle}"\t"{candidate}"'
            prior = 1.0 if candidate == "red" else 3.0
            active.append(f"{prefix}\t{prior - 0.5 * (needle == candidate)}\t2.0")
            baseline.append(f"{prefix}\t{prior}\t2.0")
        rows = list(ablation_residual("\n".join(active), "\n".join(baseline)))
        self.assertEqual(rows[0][2:], ("nerva_memory_delta", 6, 12, 6, 0, "+0.500000000"))
