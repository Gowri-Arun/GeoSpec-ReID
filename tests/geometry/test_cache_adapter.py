import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from fixtures.geometry.generate_fixture import generate
from geometry.cache_adapter import load_tracklets


class CacheAdapterTests(unittest.TestCase):
    def test_valid_streams_provenance_and_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            generate(directory); root = Path(directory); before = {p.name: p.read_bytes() for p in root.iterdir()}
            hyper = load_tracklets(root); frames = load_tracklets(root, "frame_cls", root / "timestamps.json")
            self.assertEqual(len(hyper), 4); self.assertEqual(hyper[0].features.shape, (6, 4)); self.assertEqual(hyper[0].representation, "poincare_ball")
            self.assertEqual(frames[0].representation, "euclidean_cls"); self.assertEqual(frames[0].temporal_position_kind, "timestamps")
            self.assertTrue(np.array_equal(hyper[0].temporal_positions, np.asarray(hyper[0].sampled_frame_indices, dtype=np.float64)))
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})
            self.assertEqual(hyper[1].duplicate_interval_indices, (1,))

    def test_rejects_missing_manifest_nonfinite_and_bad_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "manifest"): load_tracklets(directory)
        with tempfile.TemporaryDirectory() as directory:
            generate(directory); root = Path(directory); archive = root / "chunk_000000.npz"
            with np.load(archive) as values:
                arrays = {name: values[name] for name in values.files}
            arrays["frame_cls"] = arrays["frame_cls"].copy(); arrays["frame_cls"][0, 0, 0] = np.nan; np.savez(archive, **arrays)
            with self.assertRaisesRegex(ValueError, "non-finite"): load_tracklets(root, "frame_cls")
            (root / "timestamps.json").write_text(json.dumps({"timestamps": {}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance"): load_tracklets(root, timestamp_sidecar=root / "timestamps.json")

    def test_rejects_manifest_chunk_metadata_and_dimension_mismatches(self):
        with tempfile.TemporaryDirectory() as directory:
            generate(directory); root = Path(directory)
            manifest = json.loads((root / "cache_manifest.json").read_text(encoding="utf-8")); manifest["chunks"] = ["missing.npz"]
            (root / "cache_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "chunks differ"): load_tracklets(root)
        with tempfile.TemporaryDirectory() as directory:
            generate(directory); root = Path(directory); metadata_path = root / "chunk_000000.json"; metadata = json.loads(metadata_path.read_text(encoding="utf-8")); metadata[0]["sampled_frame_indices"] = [0, 3, 2, 4, 5, 6]
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nondecreasing"): load_tracklets(root)
        with tempfile.TemporaryDirectory() as directory:
            generate(directory); root = Path(directory); archive = root / "chunk_000000.npz"
            with np.load(archive) as values: arrays = {name: values[name] for name in values.files}
            arrays["hyperbolic_temporal"] = arrays["hyperbolic_temporal"][:, :, :-1]; np.savez(archive, **arrays)
            with self.assertRaisesRegex(ValueError, "dimensions"): load_tracklets(root)
