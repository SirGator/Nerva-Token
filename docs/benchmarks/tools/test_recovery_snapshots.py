from hashlib import sha256
from struct import pack
from unittest import TestCase

from recovery_snapshots import untimed
from recovery_repeat import comparable


def snapshot(*, header=b"training state", seconds=1., data=b"optimizer"):
    header += pack("<d",seconds)
    content = b"NVDSTEP1"+pack("<I",len(header))+header+data
    return content+sha256(content).digest()


class Rebuild(TestCase):
    def test_only_elapsed_seconds_and_their_checksum_may_vary(self):
        a = untimed(snapshot())
        self.assertEqual(a,untimed(snapshot(seconds=2.)))
        self.assertNotEqual(a,untimed(snapshot(header=b"training State")))
        self.assertNotEqual(a,untimed(snapshot(data=b"Optimizer")))
        with self.assertRaises(ValueError):
            untimed(snapshot()[:-1])
        with self.assertRaises(ValueError):
            untimed(snapshot(seconds=float("nan")))
        with self.assertRaises(ValueError):
            untimed(snapshot(header=b""))

    def test_rebuild_keeps_stimulus_native_output_and_cpu_features(self):
        row = dict(engine="a", cpu_s=1., trials=[
            dict(outputs="2.", requests="drive", margin=.1, sha256="model", peak_rss_kib=7)])
        other = dict(row,engine="b",cpu_s=2.)
        self.assertEqual(comparable(row),comparable(other))
        for key in ("outputs","requests","margin","sha256"):
            changed = dict(row,trials=[dict(row["trials"][0],**{key:"other"})])
            self.assertNotEqual(comparable(row),comparable(changed))
