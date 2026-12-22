import unittest

from halting_packing import verify


class HaltingPackingTests(unittest.TestCase):
    def test_requires_matching_depth_and_valid_observed_packed_work(self):
        key = ("pg55.txt", "adaptive")
        serial = {key: {"iterations": "2000", "loss": "3.6"}}
        row = {**serial[key], "packed_iterations": "280", "peak_lanes": "8", "neuron_updates": "80000"}
        verify(serial, {key: row})
        with self.assertRaisesRegex(ValueError, "loss differs"):
            verify(serial, {key: {**row, "iterations": "2001"}})
        with self.assertRaisesRegex(ValueError, "invalid packed work"):
            verify(serial, {key: {**row, "packed_iterations": "200"}})


if __name__ == "__main__":
    unittest.main()
