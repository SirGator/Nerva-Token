"""Protect paired generation against training-only flags and missing archives."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from paired_snapshot_generation import generation_command, wait_for_validation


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
                        "--replay-segment=12", "--head-init-reference-width=119", "--cuda-device=0",
                        "--resume-from=earlier-training.nt", "--transformer-resume-from=earlier-transformer.nt"]
            command, selected = generation_command(template, root / "output", 512, 149)
            self.assertEqual(selected, prompts)
            self.assertEqual(command[5], "512")
            self.assertIn(f"--transformer-resume-from={snapshot}", command)
            self.assertIn(f"--reference-from={checkpoint / 'model.nt'}", command)
            self.assertIn("--cuda-device=0", command)
            self.assertNotIn("--replay-segment=12", command)
            self.assertNotIn("--resume-from=earlier-training.nt", command)
            self.assertEqual([arg for arg in command if arg.startswith("--transformer-resume-from=")],
                             [f"--transformer-resume-from={snapshot}"])
            self.assertNotIn("--head-init-reference-width=119", command)
            final = run / "validation-1024"
            final.mkdir()
            (final / "model.nt").write_bytes(b"nerva")
            transformer.write_bytes(b"transformer")
            final_command, _ = generation_command(template, root / "final", 1024, 149)
            self.assertIn(f"--transformer-resume-from={transformer}", final_command)
            ablated, _ = generation_command(
                template, root / "ablated", 512, None, needle_recall=True,
                nerva_archive=checkpoint / "model.nt", ablate_archive=True,
            )
            self.assertIn("--paired-needle-recall", ablated)
            self.assertIn("--reference-readout=backbone", ablated)
            with self.assertRaisesRegex(ValueError, "missing paired input"):
                generation_command(template, root / "output", 256, 149)

    def test_waits_for_paired_validation_and_detects_a_stopped_job(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "train.log"
            log.write_text("full_validation_update=768 loss=5.0\n")
            with patch("paired_snapshot_generation.process_identity", return_value=None):
                with self.assertRaisesRegex(ValueError, "ended before validation update 768"):
                    wait_for_validation(log, 768, 42)
            with log.open("a") as out:
                out.write("validation_update=768 nerva=5.0 transformer=6.0\n")
            with patch("paired_snapshot_generation.time.sleep") as sleep:
                wait_for_validation(log, 768, 42)
                sleep.assert_not_called()
            with patch("paired_snapshot_generation.process_identity", return_value=None):
                with self.assertRaisesRegex(ValueError, "ended before validation update 768 was saved"):
                    wait_for_validation(log, 768, 42, final=True)

    def test_wait_rejects_reuse_of_the_training_pid(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "train.log"
            log.write_text("update=760 train_loss=5.0\n")
            with patch("paired_snapshot_generation.process_identity", side_effect=["old", "new"]):
                with self.assertRaisesRegex(ValueError, "ended before validation update 768"):
                    wait_for_validation(log, 768, 42)


if __name__ == "__main__":
    unittest.main()
