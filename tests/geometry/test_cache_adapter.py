import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fixtures.geometry.generate_fixture import generate
from geometry.cache_adapter import load_tracklets
from tools.feature_extraction import write_cache_manifest


class CacheAdapterTests(unittest.TestCase):
    def refresh_manifest(self, root):
        manifest = json.loads((root / "cache_manifest.json").read_text(encoding="utf-8"))
        (root / "cache_manifest.json").unlink()
        write_cache_manifest(root, manifest["dataset_split"], manifest["protocol"], manifest["tracklet_count"],
                             manifest["compatibility"], manifest["extraction"])

    def test_valid_canonical_streams_provenance_units_and_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "cache"
            sidecar_path = Path(directory) / "timestamps.json"
            generate(root, sidecar_path)
            before = {path.name: path.read_bytes() for path in root.iterdir()}
            hyper = load_tracklets(root)
            frames = load_tracklets(root, "frame_cls", sidecar_path)
            self.assertEqual(len(hyper), 4)
            self.assertEqual({record.modality for record in hyper}, {0, 1})
            self.assertEqual(hyper[0].features.shape, (6, 4))
            self.assertEqual(hyper[0].representation, "poincare_ball")
            self.assertEqual(hyper[0].temporal_unit, "frame_index")
            self.assertEqual(hyper[0].timestamp_provenance, "cached sampled_frame_indices")
            self.assertEqual(frames[0].representation, "euclidean_cls")
            self.assertEqual(frames[0].temporal_position_kind, "timestamps")
            self.assertEqual(frames[0].temporal_unit, "seconds")
            self.assertTrue(np.array_equal(hyper[0].temporal_positions, np.asarray(hyper[0].sampled_frame_indices)))
            self.assertEqual(before, {path.name: path.read_bytes() for path in root.iterdir()})
            self.assertEqual(hyper[1].duplicate_interval_indices, (1,))

    def test_rejects_invalid_schema_provenance_temporal_units_and_modality(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "manifest"):
                load_tracklets(root)
        with tempfile.TemporaryDirectory() as directory:
            generate(directory)
            root = Path(directory)
            manifest_path = root / "cache_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["compatibility"].pop("frame_sampling")
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema"):
                load_tracklets(root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "cache"
            sidecar_path = Path(directory) / "timestamps.json"
            generate(root, sidecar_path)
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            sidecar.pop("temporal_unit")
            sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "temporal_unit"):
                load_tracklets(root, timestamp_sidecar=sidecar_path)
        with tempfile.TemporaryDirectory() as directory:
            generate(directory)
            root = Path(directory)
            metadata_path = root / "chunk_000000.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata[0]["modality"] = 2
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            self.refresh_manifest(root)
            with self.assertRaisesRegex(ValueError, "modality"):
                load_tracklets(root)

    def test_canonical_loader_rejects_modified_arrays_before_geometry_reads_them(self):
        with tempfile.TemporaryDirectory() as directory:
            generate(directory)
            root = Path(directory)
            archive = root / "chunk_000000.npz"
            with np.load(archive) as values:
                arrays = {name: values[name] for name in values.files}
            arrays["frame_cls"] = arrays["frame_cls"].copy()
            arrays["frame_cls"][0, 0, 0] = np.nan
            np.savez(archive, **arrays)
            with self.assertRaisesRegex(ValueError, "modified"):
                load_tracklets(root, "frame_cls")

    def test_rejects_streams_with_invalid_temporal_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            generate(directory)
            root = Path(directory)
            archive = root / "chunk_000000.npz"
            with np.load(archive) as values:
                arrays = {name: values[name] for name in values.files}
            arrays["hyperbolic_temporal"] = arrays["hyperbolic_temporal"][:, :-1, :]
            np.savez(archive, **arrays)
            self.refresh_manifest(root)
            with self.assertRaisesRegex(ValueError, "temporal dimensions"):
                load_tracklets(root)
