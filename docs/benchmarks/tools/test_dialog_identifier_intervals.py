import unittest

import dialog_identifier_intervals as x


class IdentifierTiming(unittest.TestCase):
    def test_matched_timing(self):
        normal = x.d.recipe(16464)
        self.assertEqual(normal, x.recipe(16464, "plain"))
        self.assertEqual(x.UPDATES, 4536)
        for k, config in x.ARMS.items():
            if config:
                mode, at, durations, first = config
                opts = x.recipe(16464, k)
                self.assertEqual(normal, opts[:-4])
                self.assertEqual((opts[-3], opts[-1]), (mode, first))
                self.assertEqual(
                    opts[-2].split(","), ["0" if n == 0 else f"{at}:{n}" for n in durations]
                )
                blocks, extra = divmod(x.UPDATES + 1 - first, len(durations))
                self.assertEqual((blocks * sum(durations) * 32, extra), (145152, 0))
        self.assertEqual(x.options("before2")[-2:], ["--prompt-wait", "2"])
        self.assertEqual(x.options("after2")[-2:], ["--response-wait", "2"])

    def test_two_directions_and_all_durations_required(self):
        expected = None
        for mode in x.EVAL:
            q = x.timing.questions(mode)
            rows = [
                {"key": z.key, "prompt": z.prompt, "tokens": 5, "stop": "stop", "text": z.answer}
                for z in q
            ]
            complete, stats = x.outcomes(q, rows)
            if expected is None:
                expected = complete
            self.assertEqual((len(complete), stats["correct"]), (256, 512))
            self.assertEqual(complete, expected)
            rows[1]["text"] = rows[0]["text"]
            singles, stats = x.outcomes(q, rows)
            self.assertEqual((len(singles), stats["correct"]), (255, 511))
            with self.assertRaises(ValueError):
                x.outcomes(q[:-2], rows[:-2])
            with self.assertRaises(ValueError):
                x.outcomes(q[2:] + q[:2], rows)
