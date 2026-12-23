import tempfile
import unittest
from pathlib import Path

from halting_frontier import frontier, load_sweep


class HaltingFrontierTests(unittest.TestCase):
    def test_packed_counts_respect_depth_and_lane_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sweep.tsv"
            header = "document\tpolicy\tminimum\tmaximum\ttolerance\ttargets\tloss\titerations\tpacked_iterations\tpeak_lanes\n"
            valid = "validation\tfull\t2\t2\t0.001\t8\t2.0\t16\t8\t2\n"
            path.write_text(header + valid)
            self.assertEqual(len(load_sweep(path)), 1)
            path.write_text(header + valid.replace("\t16\t8\t2", "\t16\t7\t2"))
            with self.assertRaisesRegex(ValueError, "work counts"):
                load_sweep(path)

    def test_frontier_requires_matched_documents_and_preserves_tradeoffs(self):
        full = ("full", 2, 2, 0.001)
        adaptive = ("adaptive", 1, 2, 1.05)
        worse = ("adaptive", 1, 2, 1.1)
        rows = {full: (2.0, 16, 8, 8, "validation"), adaptive: (2.1, 12, 6, 8, "validation"),
                worse: (2.2, 13, 7, 8, "validation")}
        self.assertEqual(dict(frontier([rows, rows])), {full: True, adaptive: True, worse: False})
        other = {key: (*value[:4], "test") for key, value in rows.items()}
        with self.assertRaisesRegex(ValueError, "documents"):
            list(frontier([rows, other]))
