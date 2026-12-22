import json
import tempfile
import unittest
from pathlib import Path

from prose_paired_checkpoint import archives_for, ready


class PairedCheckpointTests(unittest.TestCase):
    def test_final_archive_requires_strict_evaluation_and_final_publication(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            nerva = root / "validation-2048" / "model.nt"
            transformer = root / "transformer.nt"
            command = [
                "train_text", "train", "valid", "test", "output", "2048",
                f"--reference-from={nerva}", f"--transformer-resume-from={transformer}",
            ]
            with self.assertRaises(ValueError):
                archives_for(command, 2048, final=True)
            command.append("--paired-evaluation-only")
            paths = archives_for(command, 2048, final=True)
            nerva.parent.mkdir()
            nerva.touch()
            transformer.touch()
            validation = "full_validation_update=2048 loss=6.6"
            self.assertFalse(ready(validation, 2048, paths, final=True))
            self.assertFalse(ready(validation + '\ntransformer_checkpoint="wrong"', 2048,
                                   paths, final=True))
            self.assertTrue(ready(validation + "\ntransformer_checkpoint=" + json.dumps(str(transformer)),
                                  2048, paths, final=True))

    def test_waits_for_matching_publication_and_both_archives(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            nerva = root / "validation-1536" / "model.nt"
            transformer = root / "transformer.nt.update-1536"
            command = [
                "train_text", "train", "valid", "test", "output", "1536",
                f"--reference-from={nerva}", f"--transformer-resume-from={transformer}",
            ]
            paths = archives_for(command, 1536)
            nerva.parent.mkdir()
            nerva.touch()
            published = "transformer_checkpoint_update=1536 path=archive"
            self.assertFalse(ready(published, 1536, paths))
            transformer.touch()
            self.assertFalse(ready("full_validation_update=1536 loss=6.6", 1536, paths))
            self.assertFalse(ready("transformer_checkpoint_update=15360 path=archive", 1536, paths))
            self.assertTrue(ready(published, 1536, paths))
            command[-1] += "0"
            with self.assertRaises(ValueError):
                archives_for(command, 1536)
