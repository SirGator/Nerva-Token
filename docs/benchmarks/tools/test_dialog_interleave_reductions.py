import gzip
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import dialog_interleave_reductions as bench


def read(name):
    path = Path(__file__).resolve().parents[1] / "dialog-interleave" / f"{name}.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))


class EdgeSums(unittest.TestCase):
    def test_device_and_prototype_export_reference_graph(self):
        runs = read("reductions")
        ref, _ = bench.check(runs)
        old = read("dialogs")["experiments"]["turns1"][1]
        self.assertEqual(
            ref["model"], bench.run.check_run(old, *bench.run.setup("turns1", 512), True)
        )
        runs[-1]["curve"][3]["edges"] = "1"
        with self.assertRaises(ValueError):
            bench.check(runs)

    def test_order_and_executable_control(self):
        runs = read("reductions")
        runs[0], runs[1] = runs[1], runs[0]
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            bench.check(runs)
        runs[0], runs[1] = runs[1], runs[0]
        runs[-1]["meta"]["engine_sha256"] = runs[1]["meta"]["engine_sha256"]
        with self.assertRaisesRegex(ValueError, "changed executable"):
            bench.check(runs)

    def test_hashes_must_agree_across_binary_builds(self):
        traces = read("reduction-profiles")
        with redirect_stdout(StringIO()):
            bench.time_profile(traces)
            name = "delta/r1/b16.tsv"
            original = traces[name].splitlines()[1].split()[-1]
            traces[name] = traces[name].replace(original, "1" * 64)
            with self.assertRaisesRegex(ValueError, "different preflight"):
                bench.time_profile(traces)


if __name__ == "__main__":
    unittest.main()
