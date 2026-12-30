import unittest

import dialog_word_preparation as x


class Preparation(unittest.TestCase):
    def test_exact_onset_and_matching_content(self):
        for quiet, cue, n in (("quiet", "cue", 1), ("rest", "sustain", 4)):
            g0, seq0, c0 = x.prepare(16530, "within-negative-" + quiet)
            g, seq, c = x.prepare(16530, "within-negative-" + cue)
            self.assertEqual(list(g0), list(g))

            def when(opts, prefix):
                onset = list(map(int, opts[opts.index("--quiet-start") + 1].split(",")))
                markers = opts[opts.index("--input-pauses") + 2]
                for mark in markers.split(","):
                    if mark != "0":
                        self.assertEqual(int(mark.split(":")[0]), 2 + prefix)
                return [k + prefix for k in onset]

            self.assertEqual(when(c0, 0), when(c, n))

            def plain(batch, cue_length=n):
                return tuple(
                    x.w.Case(q.prompt.removeprefix("|" * cue_length), q.answer) for q in batch
                )

            self.assertEqual([plain(batch) for batch in seq], seq0)
            for name in g:
                self.assertEqual(
                    [list(plain(batch)) for batch in g[name]], [list(batch) for batch in g0[name]]
                )

    def test_replacing_the_cue_preserves_physical_clock(self):
        g = x.d.e.panel(16530)["novel"]
        for m in ("cue", "sustain"):
            data = {}
            for name, starts, lead in x.conditions(m):
                rows = x.o.requests(g, starts, x.DELAYS, lead=lead)
                data[name] = set()
                for s, t, q, line in rows:
                    left, delay, _, right, onset, _ = line.rstrip().split("\t")
                    self.assertEqual(bytes.fromhex(left + right).decode(), lead + q.prompt)
                    self.assertEqual((delay, onset), (str(t), "onset=" + str(s)))
                    data[name].add((s + len(lead), t, q))
            self.assertEqual(data["issued"], data["removed"])
            self.assertEqual(len(data["issued"]), 144 * len(x.STARTS) * len(x.DELAYS))
