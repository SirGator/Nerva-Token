"""Paired exposure and same-receiver bounds on projection surgery."""
from direct_local_retrain import REPLAY, check_projection, check_replay, cross, read
import unittest


class Retrain(unittest.TestCase):
    def test_exact_paired_slots(self):
        history = [(1, 270, "E", 0.), (2, 274, "I", 0.), (3, 281, "E", .01)]
        for a, good, bad in [
                ("prune-i", {0:270, 2:281}, {0:270, 1:274}),
                ("refill-e", {0:270, 1:275, 2:281}, {0:270, 1:279, 2:281}),
                ("prune-e", {0:270, 1:274}, {1:274, 2:271}),
                ("both", {0:270, 1:274, 2:281}, {0:270, 1:279, 2:281})]:
            with self.subTest(a=a):
                start = 32001+80
                def test(row):
                    check_projection(history, 136, a, {i+start:x for i,x in row.items()})
                test(good)
                with self.assertRaises(ValueError):
                    test(bad)

    def test_metadata_typed_or_archived_and_replay_guard(self):
        rows = [r for r in read(cross.ROOT / "results.tsv") if (int(r["seed"]), r["arm"]) == REPLAY]
        check_replay(rows)
        rows[0]["model_bytes"] = int(rows[0]["model_bytes"])
        check_replay(rows)
        for k, v in [("sha256","ff"*32), ("nll", "3"), ("hits", "4"), ("model_bytes",1)]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                check_replay([dict(rows[0], **{k:v}), *rows[1:]])


if __name__ == "__main__":
    unittest.main()
