import io
import unittest

import dialog_identifier_feedback as x


class FeedbackTest(unittest.TestCase):
    def test_context_and_return_are_independent_contrasts(self):
        def row(first, second):
            return [None] * 6 + [first, 0, second, 0]

        self.assertEqual(x.contrast(row(-1, -3), row(-1, -3)), (2, 1, 0))
        self.assertEqual(x.contrast(row(4, -4), row(4, -4)), (0, 4, 0))
        self.assertEqual(x.contrast(row(2, 2), row(-2, -2)), (0, 0, 2))

    def test_only_equal_length_unmerged_reversals(self):
        for arm in x.PROBES:
            qs = list(x.queries(arm))
            self.assertEqual(len(qs), 448)
            for a, b in zip(qs[::2], qs[1::2], strict=True):
                self.assertEqual(a.name, b.name[::-1])
                self.assertEqual(x.ports(a), x.ports(b)[::-1])
                self.assertEqual((a.op, a.n), (b.op, b.n))
                self.assertTrue({a.name, b.name}.isdisjoint(x.lex.SINGLE))
            self.assertEqual(len(x.requests(arm).splitlines()), 448)

    def test_decision_is_after_stimulus_and_free_dynamics(self):
        for arm, probe in x.TIMED.items():
            first = x.requests(arm).splitlines()[0].split("\t")
            self.assertEqual(list(map(int, first[3:])), [probe.wait, x.END - probe.ticks])
            qs = list(x.queries(arm))
            src = [{"ids": list(x.ports(q))} for q in qs]

            def values(qs=qs, probe=probe):
                for q in qs:
                    i, j = x.ports(q)
                    for t in range(x.END + 1):
                        y = j if t == probe.ticks + probe.output else i
                        yield (t, 0, 0.0, 0.0, y, y, 0.0, 1.0, 0.0, 1.0)

            stats, _ = x.analyze(arm, src, values())
            self.assertEqual(stats["same-second"], 448)

    def test_response_sensitivity_is_independent_of_top_rank(self):
        arm = "full"
        qs = list(x.queries(arm))
        src = [{"ids": [x.ports(q)[0], x.ports(q)[1]]} for q in qs]
        lines = []
        for q in qs:
            i, j = x.ports(q)
            for t in range(x.END + 1):
                top = i if t == 0 else j
                lines.append(
                    f"{t} 0 0 0 {top} {top} 0 1 0 1\n"
                    if t < 3
                    else f"{t} 1 0.1 1 {top} {top} 0 1 -1 1\n"
                )
        packed = x.pack(io.StringIO("".join(lines)))
        stats, _ = x.analyze(arm, src, x.FMT.iter_unpack(packed))
        self.assertEqual(stats["prefix"], 448)
        self.assertEqual(stats[2, "any"], 0)
        self.assertEqual(stats[3, "self"], 448)
        self.assertEqual(stats[3, "winner"], 0)
        bad = list(x.FMT.iter_unpack(packed))
        bad[3] = (3, 0, *bad[3][2:])
        with self.assertRaises(ValueError):
            x.analyze(arm, src, iter(bad))
