import unittest

import dialog_word_serial_feedback as d


class FeedbackTest(unittest.TestCase):
    def test_silence_uses_three_ticks(self):
        head = b"ABC|DEF1".hex()
        self.assertEqual(d.request("ABC|DEF1", [None]), f"{head}\t5\tintact\t\n")
        self.assertEqual(
            d.request("ABC|DEF1", ["A", None]), f"{head}\t2\tintact\t\tstimulus=41/5\n"
        )
        self.assertEqual(
            d.request("ABC|DEF1", ["A", "B"]),
            f"{head}\t2\tintact\t\tstimulus=41/2\tstimulus=42/2\n",
        )
        self.assertRaises(ValueError, d.request, "ABC|DEF1", ["?"])

    def test_timing_and_consistency(self):
        panel = [d.x.block("ABC", "ACD", "late")]
        values = []
        free = {}
        for q, _, _, k, _, _ in d.probes(panel):
            free[q.prompt] = q.answer + "F"
            z = ["1" if t == q.answer[k] else "0" for t in d.w.SYMBOLS]
            values.append(" ".join([str(10 + 3 * k), *z]))
        packed = d.pack(iter(values), panel)
        self.assertEqual(len(packed), 24 * d.ROW.size)
        stats = d.count(panel, free, packed)
        self.assertEqual(stats[(0, 1), "free"], 2)
        self.assertEqual(stats[(1, 1), "other", "n"], 0)
        self.assertEqual(stats[(0, 2), "other", "n"], 2)
        self.assertEqual(stats[(1, 2), "silent", "n"], 2)
        self.assertRaises(ValueError, d.pack, iter(values[1:]), panel)
        values[0] = values[0].replace("13 ", "12 ")
        self.assertRaises(ValueError, d.pack, iter(values), panel)
        free["ABC|ACD1"] = "ADDDD"
        self.assertRaises(ValueError, d.count, panel, free, packed)


if __name__ == "__main__":
    unittest.main()
