import unittest

import dialog_identifier_compound_prefix as a


class PriorActivity(unittest.TestCase):
    def test_matched_histories(self):
        plan = list(a.plan())
        self.assertEqual(len(plan), 31)
        panel = a.ref.items()
        self.assertEqual(len(a.requests(panel).splitlines()), 31 * 97)
        for label in a.PREFIXES:
            self.assertEqual(
                [(n, k) for v, k, n, s in plan if v == label], [(24, m) for m in a.MODES]
            )
        self.assertEqual([n for v, m, n, t in plan if m == "silent"], list(a.LENGTHS))

    def test_output_must_match_active_ports_and_query_length(self):
        ports = ["", "", "61", "62", "ff"]
        case = a.ref.items()[0]
        self.assertEqual(a.reply(case, "stop\t33\t2\t61\t2,1", 33, ports)["text"], "a")
        self.assertEqual(a.reply(case, "invalid\t33\t2\tff\t4,1", 33, ports)["raw_hex"], "ff")
        for line in (
            "stop\t33\t2\t61\t3,1",
            "stop\t33\t2\t61\t2,0",
            "stop\t33\t2\t61\t8,1",
            "stop\t34\t2\t61\t2,1",
            "stop\t33\t2\t61\t1,1",
            "invalid\t33\t2\t61\t2,1",
            "length\t33\t1\t61\t2",
        ):
            with self.assertRaises(ValueError):
                a.reply(case, line, 33, ports)


if __name__ == "__main__":
    unittest.main()
