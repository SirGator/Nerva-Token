"""Protect paired generation against training-only flags and missing archives."""

from pathlib import Path
import tempfile
import unittest

from paired_snapshot_generation import generation_command


class PairedSnapshotGenerationTests(unittest.TestCase):
    def test_builds_generation_command_for_the_same_checkpoint_update(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "training"
            checkpoint = run / "validation-512"
            checkpoint.mkdir(parents=True)
            (checkpoint / "model.nt").write_bytes(b"nerva")
            transformer = root / "transformer.nt"
            snapshot = root / "transformer.nt.update-512"
            snapshot.write_bytes(b"transformer")
            prompts = root / "prompts.txt"
            prompts.write_text(" a prompt \n")
            template = ["train_text", "train", "validation", "test", str(run), "1024", "--transformer",
                        f"--transformer-checkpoint={transformer}", f"--compare-prompts={prompts}",
                        "--replay-segment=12", "--head-init-reference-width=119", "--cuda-device=0"]
            command, selected = generation_command(template, root / "output", 512, 149)
            self.assertEqual(selected, prompts)
            self.assertEqual(command[5], "512")
            self.assertIn(f"--transformer-resume-from={snapshot}", command)
            self.assertIn(f"--reference-from={checkpoint / 'model.nt'}", command)
            self.assertIn("--cuda-device=0", command)
            self.assertNotIn("--replay-segment=12", command)
            self.assertNotIn("--head-init-reference-width=119", command)
            with self.assertRaisesRegex(ValueError, "missing paired input"):
                generation_command(template, root / "output", 256, 149)


if __name__ == "__main__":
    unittest.main()
