"""Current device array sizes and read-only compatibility with earlier probes."""
import contextlib
import io
from pathlib import Path
import unittest

from direct_device import DENSE_PROBE, PROBES, STAGES, check_stream_bytes, read, report
from direct_device_index import audit

ROOT = Path(__file__).resolve().parents[1]


class DeviceBytesTest(unittest.TestCase):
    def test_current_stream_and_corrupt_measurement(self):
        rows = [dict(neurons="64", degree="4", vocab="8", device_bytes="8816", stage=stage)
                for stage in STAGES[6:]]
        check_stream_bytes(rows)
        rows[-1]["device_bytes"] = "8812"
        with self.assertRaises(ValueError):
            check_stream_bytes(rows, archive=True)

    def test_legacy_is_not_accepted_for_new_runs_or_mixed_layouts(self):
        rows = read(ROOT / "direct-device.tsv")
        with self.assertRaises(ValueError):
            check_stream_bytes(rows)
        row = next(r for r in rows if r["stage"] == "upload")
        row["device_bytes"] = str(int(row["device_bytes"]) + 12)
        with self.assertRaises(ValueError):
            check_stream_bytes(rows, archive=True)

    def test_archived_tables_reproduce(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for name in ("direct-device.tsv", "direct-device-fixed.tsv"):
                report(read(ROOT / name), archive=True)
            report(read(ROOT / "direct-device-compact.tsv"), PROBES + [DENSE_PROBE], archive=True)
            audit(read(ROOT / "direct-device-index.tsv"), archive=True)


if __name__ == "__main__":
    unittest.main()
