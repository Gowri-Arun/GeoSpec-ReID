import os
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

from data_loader.sampling import video_test_indices
from data_loader.vcm_data_manager import validate_vcm_metadata
from tools.checkpoint import load_checkpoint_strict
from tools.device import amp_enabled, resolve_device
from tools.eval_metrics import evaluate_vcm, evaluate_vcm_bidirectional
from tools.feature_extraction import TrainingTrackletDataset, _identity_stratified, validate_diagnostics


class BaselineInfrastructureTests(unittest.TestCase):
    def test_cpu_device_handling(self):
        device = resolve_device("cpu")
        self.assertEqual(device.type, "cpu")
        self.assertFalse(amp_enabled(device))

    def test_strict_checkpoint_validation(self):
        model = torch.nn.Linear(2, 1)
        with tempfile.TemporaryDirectory() as directory:
            good = os.path.join(directory, "good.pth")
            bad = os.path.join(directory, "bad.pth")
            torch.save(model.state_dict(), good)
            torch.save({"weight": torch.zeros(1, 3), "bias": torch.zeros(1)}, bad)
            load_checkpoint_strict(model, good, torch.device("cpu"))
            with self.assertRaisesRegex(RuntimeError, "shape mismatches"):
                load_checkpoint_strict(model, bad, torch.device("cpu"))

    def test_sampling_and_metadata_validation(self):
        self.assertEqual(video_test_indices(12, 6), [0, 2, 4, 6, 8, 10])
        self.assertEqual(video_test_indices(3, 6), [0, 1, 2, 2, 2, 2])
        names = ["frame{}".format(index) for index in range(12)]
        train = np.asarray([[0, 1, 6, 1, 0], [1, 7, 12, 1, 1]])
        test = np.asarray([[1, 1, 6, 2, 0], [0, 7, 12, 2, 1]])
        validate_vcm_metadata(names, train, names, test, np.asarray([0]), 6)
        with self.assertRaisesRegex(RuntimeError, "PID leakage"):
            leaked = test.copy()
            leaked[:, 3] = 1
            validate_vcm_metadata(names, train, names, leaked, np.asarray([0]), 6)

    def test_official_vcm_modality_encoding(self):
        # Real HITSZ-VCM track_*_info.txt uses 1=IR, 2=RGB; legacy {0, 1} is covered above.
        names = ["frame{}".format(index) for index in range(12)]
        train = np.asarray([[2, 1, 6, 1, 3], [1, 7, 12, 1, 4]])
        test = np.asarray([[1, 1, 6, 2, 1], [2, 7, 12, 2, 2]])
        validate_vcm_metadata(names, train, names, test, np.asarray([0]), 6)
        for codes in ([0, 2], [3, 1]):
            bad = test.copy()
            bad[:, 0] = codes
            with self.assertRaisesRegex(RuntimeError, "invalid modality codes"):
                validate_vcm_metadata(names, train, names, bad, np.asarray([0]), 6)
        same = test.copy()
        same[:, 0] = 2
        with self.assertRaisesRegex(RuntimeError, "disjoint single-modality"):
            validate_vcm_metadata(names, train, names, same, np.asarray([0]), 6)

    def test_checkpoint_ignores_only_listed_unexpected_keys(self):
        model = torch.nn.Linear(2, 1)
        ignore = dict(ignore_unexpected_keys=("logit_scale",), ignore_unexpected_prefixes=("text_encoder.",))
        extras = {"logit_scale": torch.zeros(()), "text_encoder.ln_final.weight": torch.zeros(4)}
        cases = {
            "ok": dict(model.state_dict(), **extras),
            "other": dict(model.state_dict(), **extras, **{"head.weight": torch.zeros(1)}),
            "missing": dict({"weight": torch.zeros(1, 2)}, **extras),
            "shape": dict({"weight": torch.zeros(1, 3), "bias": torch.zeros(1)}, **extras),
        }
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for name, state in cases.items():
                paths[name] = os.path.join(directory, name + ".pth")
                torch.save(state, paths[name])
            cpu = torch.device("cpu")
            self.assertEqual(load_checkpoint_strict(model, paths["ok"], cpu, **ignore),
                             ["logit_scale", "text_encoder.ln_final.weight"])
            with self.assertRaisesRegex(RuntimeError, "unexpected keys: logit_scale"):
                load_checkpoint_strict(model, paths["ok"], cpu)
            for name, message in (("other", "unexpected keys: head.weight"), ("missing", "missing keys: bias"),
                                  ("shape", "shape mismatches: weight")):
                with self.assertRaisesRegex(RuntimeError, message):
                    load_checkpoint_strict(model, paths[name], cpu, **ignore)
            # A key the model defines is never ignored, even if it matches an ignore rule.
            with self.assertRaisesRegex(RuntimeError, "shape mismatches: weight"):
                load_checkpoint_strict(model, paths["shape"], cpu, ignore_unexpected_prefixes=("w",))

    def test_diagnostic_shapes(self):
        diagnostics = {
            "frame_cls": torch.zeros(2, 6, 768),
            "hyperbolic_temporal": torch.zeros(2, 6, 768),
            "hierarchical_memory": torch.zeros(2, 6, 6, 768),
            "retrieval_embedding": torch.zeros(2, 1536),
        }
        validate_diagnostics(diagnostics, 2, 6)

    def test_identity_stratification_keeps_both_modalities(self):
        records = [
            {"pid": pid, "modality": modality, "tracklet_id": "{}:{}".format(pid, index)}
            for pid in (1, 2) for modality in (0, 1) for index in range(2)
        ]
        selected = _identity_stratified(records, limit=8)
        self.assertEqual(len(selected), 8)
        for pid in (1, 2):
            self.assertEqual(sum(record["pid"] == pid and record["modality"] == 0 for record in selected), 2)
            self.assertEqual(sum(record["pid"] == pid and record["modality"] == 1 for record in selected), 2)

    def test_extraction_metadata_retains_sampling_and_temporal_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index in range(7):
                path = os.path.join(directory, "frame_{:02d}.png".format(index))
                Image.new("RGB", (2, 2)).save(path)
                paths.append(path)
            tracklets = [(tuple(paths), 7, 3), (tuple(paths), 7, 4)]
            samples = type("Samples", (), {"train_rgb": tracklets, "train_ir": tracklets})()
            transform = lambda image: torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()
            dataset = TrainingTrackletDataset(samples, transform, sequence_length=6, limit=4)
            frames, metadata = dataset[0]
            self.assertEqual(tuple(frames.shape), (18, 2, 2))
            self.assertEqual(metadata["tracklet_length"], 7)
            self.assertEqual(metadata["sampled_frame_indices"], [0, 2, 4, 6, 6, 6])
            self.assertEqual(len(metadata["available_timestamps"]), 7)
            self.assertEqual(len(metadata["timestamps"]), 6)

    def test_dot_product_evaluation_parity(self):
        query = np.asarray([[1.0, 0.0], [0.0, 1.0]])
        gallery = np.asarray([[1.0, 0.0], [0.0, 1.0]])
        pids = np.asarray([10, 20])
        query_cams = np.asarray([0, 0])
        gallery_cams = np.asarray([1, 1])
        direct_cmc, direct_map = evaluate_vcm(-(query @ gallery.T), pids, pids, query_cams, gallery_cams)
        cmc, mean_ap, reverse_cmc, reverse_map = evaluate_vcm_bidirectional(
            query, gallery, pids, pids, query_cams, gallery_cams
        )
        self.assertTrue(np.array_equal(cmc, direct_cmc))
        self.assertEqual(float(mean_ap), float(direct_map))
        self.assertEqual(float(reverse_cmc[0]), 1.0)
        self.assertEqual(float(reverse_map), 1.0)


if __name__ == "__main__":
    unittest.main()
