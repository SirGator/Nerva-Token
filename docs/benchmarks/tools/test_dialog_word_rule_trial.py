import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import dialog_word_rule_trial as m


class HeldOutGerman(unittest.TestCase):
    def test_primary_and_companion_budgets(self):
        seed = 16530
        mixed = m.batches(seed, "mixed")
        single = m.batches(seed, "once")
        self.assertEqual(len(mixed), 4320)
        self.assertEqual(single, mixed[:2160])
        self.assertEqual(Counter(mixed), Counter(m.batches(seed, "stages")))
        for arm, spec in m.ARMS.items():
            settings = m.settings(seed, spec)
            lengths = settings[settings.index("--turns") + 1]
            self.assertEqual(len(lengths.split(",")), 2160 if arm == "fast-once" else 4320)
            self.assertNotIn("--contrast-prefix", settings)
            self.assertNotIn(seed, m.SEEDS)

    def test_criteria_count_strict_wins(self):
        by = {}
        for i, s in enumerate(m.SEEDS):
            for name in m.ARMS:
                by[s, name] = {"joint": 54, ("sequence", 8, "full"): 115 + (i < 4)}
            if i < 14:
                by[s, "fast-stages"]["joint"] -= 16
            if i < 13:
                by[s, "fast-once"]["joint"] -= 12
        self.assertEqual(
            m.evaluate(by),
            {
                "joint": (1080, 20, True),
                "sequence": (2304, True),
                "order": (224, 14, 6, True),
                "repetition": (156, 13, 7, False),
            },
        )
        by[next(iter(m.SEEDS)), m.PRIMARY]["joint"] -= 1
        self.assertFalse(m.evaluate(by)["joint"][-1])

    def test_cached_grid_keeps_only_complete_trials(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            binary = base / "binary"
            binary.write_bytes(b"engine")
            root = base / "grid"
            trials = []

            def run(tmp, program, arm, seed, spec, training, design):
                trials.append((seed, arm))
                dest = tmp / arm / str(seed)
                dest.mkdir(parents=True)
                if seed == 2 and len(trials) == 2:
                    raise RuntimeError("interrupted")
                (dest / "model.nvt").write_bytes(b"model")
                (dest / "1.nvt").write_bytes(b"stage")
                obs = {
                    "engine_sha256": m.w.engines.digest(binary),
                    "sha256": m.w.engines.digest(dest / "1.nvt"),
                }
                v = {
                    "arm": arm,
                    "seed": seed,
                    "final": m.w.engines.digest(dest / "model.nvt"),
                    "observations": [obs],
                }
                if seed == 2:
                    m.r.write(dest / "measurements.json.gz", v)
                return v

            def launch(resume):
                return m.x.train_cached(
                    root,
                    binary,
                    1,
                    {"main": ("fast", "mixed")},
                    (1, 2),
                    lambda *_: [],
                    lambda *_: [],
                    resume,
                )

            with (
                patch.object(m.x, "one", run),
                patch.object(m.x, "vocabulary", return_value=(unittest.mock.Mock(), None)),
            ):
                with self.assertRaises(RuntimeError):
                    launch(False)
                self.assertTrue((root / "main/1/model.nvt").is_file())
                self.assertFalse((root / "main/2").exists())
                result = launch(True)
                self.assertEqual([v["seed"] for v in result["runs"]], [1, 2])
                self.assertEqual(trials, [(1, "main"), (2, "main"), (2, "main")])
                (root / "main/1/1.nvt").write_bytes(b"different")
                with self.assertRaises(ValueError):
                    launch(True)
