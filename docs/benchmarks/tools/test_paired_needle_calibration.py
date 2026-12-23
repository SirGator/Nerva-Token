"""Ensure calibration runs are compared only at matched target budgets."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from paired_needle_calibration import (
    check_budget, describe_book_splits, describe_input, readout_controls, reuse_completed_fit, training_arms,
)


class NeedleCalibrationTests(unittest.TestCase):
    def test_only_reuses_verified_fits_with_the_same_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            archive, log = root / "arm.nt", root / "arm-training.log"
            self.assertIsNone(reuse_completed_fit(source, "arm", {}, archive, log))
            stored_archive = source / archive.name
            stored_log = source / log.name
            stored_archive.write_bytes(b"trained model")
            stored_log.write_text("completed")
            manifest = {
                "binary": {"sha256": "binary"},
                "checkpoint": {"sha256": "checkpoint"},
                "training_books": [{"sha256": "book"}],
                "updates": 128,
                "training_filler_tokens": [0, 242],
            }
            (source / "inputs.json").write_text(json.dumps(manifest))
            (source / "arm-training.result.json").write_text(json.dumps({
                "fit_seconds": 20.0,
                "archive_sha256": describe_input(stored_archive)["sha256"],
                "log_sha256": describe_input(stored_log)["sha256"],
            }))
            self.assertEqual(reuse_completed_fit(source, "arm", manifest, archive, log), 20.0)
            self.assertEqual(archive.read_bytes(), stored_archive.read_bytes())
            with self.assertRaisesRegex(ValueError, "different training inputs"):
                reuse_completed_fit(source, "arm", {**manifest, "updates": 32}, archive, log)
            stored_archive.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "failed its recorded checksum"):
                reuse_completed_fit(source, "arm", manifest, archive, log)

    def test_rejects_copied_held_out_book_in_training(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            training = root / "training.txt"
            validation = root / "validation.txt"
            training.write_text("shared content")
            validation.write_text("shared content")
            with self.assertRaisesRegex(ValueError, "must be separate"):
                describe_book_splits([training], [validation])
            training.write_text("different content")
            self.assertEqual(
                describe_book_splits([training], [validation]),
                ([describe_input(training)], [describe_input(validation)]),
            )

    def test_hashes_input_contents_at_a_resolved_path(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.txt"
            path.write_bytes(b"abc")
            self.assertEqual(describe_input(path), {
                "path": str(path.resolve()),
                "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            })

    def test_requires_matching_delays_targets_and_number_of_updates(self):
        log = "needle_update=1 filler=0 targets=8 loss=3.0\nneedle_update=2 filler=32 targets=8 loss=2.0\n"
        check_budget(log, 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            check_budget(log.replace("targets=8", "targets=4", 1), 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            check_budget(log, 3)
        with self.assertRaisesRegex(ValueError, "changed"):
            check_budget(log, 2, long_filler=242)
        check_budget(log.replace("filler=32", "filler=242"), 2, long_filler=242)
        counted = log.replace("loss=3.0", "loss=3.0 inputs=112").replace(
            "loss=2.0", "loss=2.0 inputs=368"
        )
        self.assertEqual(check_budget(counted, 2), 480)
        with self.assertRaisesRegex(ValueError, "changed its input framing"):
            check_budget(counted.replace("inputs=368", "inputs=369"), 2)
        with self.assertRaisesRegex(ValueError, "only reported some"):
            check_budget(counted.replace(" inputs=368", ""), 2)

    def test_masked_only_runs_the_two_matched_word_pools(self):
        arms = training_arms(addressed=False, masked_addressed=False, diverse=False, only_masked=True)
        self.assertEqual(arms, ["masked-addressed", "masked-diverse"])

    def test_write_and_ablation_controls_share_the_masked_training_arm(self):
        controls = readout_controls("masked-diverse", ablate_mask=True, all_writes=True)
        self.assertEqual(controls, [
            ("--single-write", "masked-diverse"),
            ("--ablate-archive", "masked-diverse-ablated"),
            (None, "masked-diverse-all-writes"),
        ])
        self.assertEqual(
            readout_controls("memory", ablate_mask=True, all_writes=True), [(None, "memory")]
        )
        self.assertEqual(
            readout_controls("unmasked-diverse", ablate_mask=True, all_writes=True),
            [(None, "unmasked-diverse"), ("--ablate-archive", "unmasked-diverse-ablated")],
        )
        for arm in ("fixed-gate-diverse", "learned-gate-diverse", "learned-gate-additive"):
            self.assertEqual(
                readout_controls(arm, ablate_mask=True, all_writes=False),
                [(None, arm), ("--ablate-archive", f"{arm}-ablated")],
            )
            self.assertEqual(
                readout_controls(arm, ablate_mask=False, all_writes=False, empty_memory=True),
                [(None, arm), ("--empty-memory", f"{arm}-empty")],
            )
            self.assertEqual(
                readout_controls(arm, ablate_mask=False, all_writes=False, query_controls=True),
                [(None, arm), ("--single-write", f"{arm}-single-write"),
                 ("--aligned-query", f"{arm}-aligned-query")],
            )

    def test_attention_uses_backbone_ablation_without_delta_controls(self):
        self.assertEqual(
            readout_controls("attention-diverse", ablate_mask=True, all_writes=True,
                             empty_memory=True, query_controls=True),
            [(None, "attention-diverse"), ("--ablate-archive", "attention-diverse-ablated")],
        )

    def test_filler_control_adds_a_separate_probe_for_the_mixed_filler_arm(self):
        arm = "learned-gate-mixed-filler"
        self.assertEqual(
            readout_controls(arm, ablate_mask=True, all_writes=False, filler_control=True),
            [(None, arm), ("--ablate-archive", f"{arm}-ablated"),
             ("--mask-filler", f"{arm}-masked-filler")],
        )
