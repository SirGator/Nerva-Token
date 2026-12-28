"""Small corruptions must not survive the independent stream audit."""
import unittest

from direct_local_complementary import GAPS, graph, inspect, schedule
from direct_local_continuity import target


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.order = schedule(16052)
        self.row = dict(shift="1", arm="full", edges="0:12:5:E:0.1:1",
                        choices="".join(str(target(k//4, 1)[0])+"4" for k in self.order),
                        ticks=str(sum(16+GAPS[k%4] for k in self.order)),
                        order="".join(f"{k:x}" for k in self.order))

    def test_decisions_are_recomputed_for_each_dictionary(self):
        self.assertEqual(inspect(self.row, self.order)["correct"], 256)
        self.assertEqual(inspect(dict(self.row, shift="0"), self.order)["opposite"], 256)
        self.assertEqual(inspect(dict(self.row, choices="44"*256), self.order)["early"], 256)
        for key in ("order", "choices", "ticks"):
            with self.assertRaises(AssertionError):
                inspect(dict(self.row, **{key: self.row[key][:-1]}), self.order)

    def test_tie_is_terminal_and_does_not_consume_a_word(self):
        end = dict(self.row, choices="5", order=self.row["order"][0],
                   ticks=str(8+GAPS[self.order[0]%4]))
        self.assertEqual(inspect(end, self.order)["ties"], 1)
        for extra in ("4", "5"):
            with self.assertRaises(AssertionError):
                inspect(dict(end, choices="5"+extra), self.order)

    def test_receiver_polarity_and_input_sources_are_checked(self):
        signs = {}
        graph(self.row, signs)
        for bad in ("0:12:5:I:0.1:1", "0:0:5:E:0.1:1", "0:12:6:E:0.1:1",
                    "0:12:5:E:0.1:0", "0:12:5:E:nan:1"):
            with self.assertRaises(AssertionError):
                graph(dict(self.row, edges=bad), signs)
