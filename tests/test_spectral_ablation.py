"""End-to-end synthetic validation: tiny VCM images -> real extraction code -> caches -> ablation runner.

The backbone is a fixed random projection, so no number here says anything about HHA.
"""
import contextlib
import copy
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import extract_features
import run_spectral_ablation as runner
from core.test import test_vcm as hha_test_vcm
from data_loader.loader import Loader
from main import build_parser
from tools.feature_cache import PROTOCOL_MIN_LENGTH, load_feature_cache, require_compatible, sha256_file

PLAN = json.loads(Path(runner.DEFAULT_CONFIG).read_text(encoding="utf-8"))


def frame_module_geometry():
    """Stand-in for research/geometry: the repository's own Poincare maps behind the geometry-v1 interface."""
    from tools.spectral_descriptors import SpectralConfig, _hyperbolic_intervals

    def config_class(representation, temporal_position_kind, descriptor):
        return SimpleNamespace(representation=representation, temporal_position_kind=temporal_position_kind,
                               descriptor=descriptor, descriptor_version="geometry-v1",
                               duplicate_policy="drop_zero_duration")

    def vectors(features, positions, config):
        values = features.astype(np.float64)
        if config.descriptor == "euclidean_displacement":
            rows = np.diff(values, axis=0)
        elif config.descriptor == "origin_tangent_displacement":
            rows = np.diff(_hyperbolic_intervals(values, SpectralConfig(representation="origin_tangent")), axis=0)
        else:
            rows = _hyperbolic_intervals(values, SpectralConfig(representation="geodesic"))
        keep = np.diff(positions) > 0
        return rows[keep], ((positions[:-1] + positions[1:]) / 2)[keep]

    return config_class, vectors, "stand-in"


def geometry():
    try:
        return runner.load_geometry()
    except RuntimeError:
        return frame_module_geometry()


class FakeModel(torch.nn.Module):
    """Deterministic diagnostics with HHA's names, shapes and embedding layout."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.register_buffer("weight", torch.randn(3 * 16 * 8, 768, generator=generator) / 20)

    def extract_diagnostics(self, frames):
        cls = (frames.flatten(1) @ self.weight).view(-1, 6, 768)
        norm = cls.norm(dim=-1, keepdim=True)
        return {"frame_cls": cls, "hyperbolic_temporal": torch.tanh(norm / 20) * cls / norm,
                "hierarchical_memory": torch.zeros(len(cls), 6, 6, 768),
                "retrieval_embedding": torch.cat([cls.mean(1), cls.amax(1)], dim=1)}

    def forward(self, x1):
        return self.extract_diagnostics(x1)["retrieval_embedding"]


class FakeBase:
    def __init__(self, config):
        self.model, self.device = FakeModel().eval(), torch.device("cpu")
        self.sequence_length, self.output_path = config.sequence_length, config.output_path

    def resume_model(self, _path):
        pass

    def set_eval(self):
        self.model.eval()


def write_vcm(root):
    """Write a small dataset in the official HITSZ-VCM layout."""
    rng = np.random.default_rng(0)
    (root / "info").mkdir(parents=True)
    layouts = {"Train": (range(1, 13), (12, 13, 17, 24)), "Test": (range(101, 107), (12, 15, 23, 24))}
    for split, (pids, lengths) in layouts.items():
        names, tracks = [], []
        for modality, folder in ((1, "ir"), (2, "rgb")):
            for pid in pids:
                identity = 120 + np.random.default_rng(pid).normal(0, 12, size=(4, 2, 3))
                tracklets = list(lengths[:2] if modality == 1 else lengths[2:])
                if split == "Test" and pid <= 102:
                    tracklets += [1, 5]
                for track, length in enumerate(tracklets, start=1):
                    camera = track + (0 if modality == 1 else 4)
                    start = len(names) + 1
                    directory = root / split / "{:04d}".format(pid) / folder / "D{}".format(camera)
                    directory.mkdir(parents=True)
                    drift = rng.normal(0, 25, size=(4, 2, 3))
                    for frame in range(1, length + 1):
                        pixels = identity + drift * np.sin(frame) + rng.normal(0, 25, size=(4, 2, 3))
                        image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
                        image.save(directory / "{}.png".format(frame))
                        names.append("{:04d}M{}D{}T1F{}.png".format(pid, modality, camera, frame))
                    tracks.append("{} {} {} {} {}".format(modality, start, len(names), pid, camera))
        lower = split.lower()
        (root / "info" / (lower + "_name.txt")).write_text("\n".join(names) + "\n", encoding="utf-8")
        (root / "info" / "track_{}_info.txt".format(lower)).write_text("\n".join(tracks) + "\n", encoding="utf-8")
        if split == "Test":
            queries = [str(i + 1) for i, row in enumerate(tracks) if row.startswith("1 ")]
            (root / "info" / "query_IDX.txt").write_text(" ".join(queries) + "\n", encoding="utf-8")


class SyntheticCaches(unittest.TestCase):
    """Extracts all three caches once per test class."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.root)
        cls.vcm = cls.root / "vcm"
        write_vcm(cls.vcm)
        (cls.root / "best_model.pth").write_bytes(b"synthetic checkpoint")
        for name, arguments in (("train", []), ("official", ["--split", "test"]),
                                ("extended", ["--split", "test", "--protocol", "extended"])):
            cls.extract(name, *arguments)

    @classmethod
    def config(cls, name, *extra):
        parser = build_parser()
        parser.add_argument("--feature_cache_dir")
        parser.add_argument("--split", default="train")
        parser.add_argument("--protocol", default="official")
        parser.add_argument("--feature_limit", type=int)
        parser.add_argument("--feature_batch_size", type=int, default=7)
        return parser.parse_args([
            "--vcm_data_path", str(cls.vcm), "--resume_test_path", str(cls.root), "--device", "cpu",
            "--img_h", "16", "--img_w", "8", "--num_workers", "0", "--test_batch", "7",
            "--output_path", str(cls.root / "logs"), "--feature_cache_dir", str(cls.root / name), *extra])

    @classmethod
    def extract(cls, name, *extra):
        with patch.object(extract_features, "Base", FakeBase), contextlib.redirect_stdout(io.StringIO()):
            extract_features.main(cls.config(name, *extra))


class AblationPipelineTests(SyntheticCaches):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.geometry = geometry()
        cls.results = {name: cls.run_plan(PLAN, name) for name in ("official", "extended")}

    @classmethod
    def run_plan(cls, plan, name, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.run(plan, cls.root / "train", cls.root / name, name, geometry=cls.geometry, **kwargs)

    def metrics(self, result, name, section="full"):
        return [result[section][direction][name] for direction in runner.DIRECTIONS]

    def test_cached_hha_equals_the_official_evaluator(self):
        with contextlib.redirect_stdout(io.StringIO()):
            config = self.config("unused")
            loaders = Loader(config)
            # print_metrics indexes Rank-20, which this small gallery does not have.
            with patch("core.test.print_metrics", return_value=""):
                cmc, mean_ap, reverse_cmc, reverse_map, _, _ = hha_test_vcm(FakeBase(config), loaders)
        forward, reverse = self.metrics(self.results["official"], "hha")
        self.assertEqual((forward["rank1"], forward["mAP"]), (float(cmc[0]), float(mean_ap)))
        self.assertEqual((reverse["rank1"], reverse["mAP"]), (float(reverse_cmc[0]), float(reverse_map)))
        saved = np.load(self.root / "logs" / "features" / "vcm_query_feat.npy")
        cache = load_feature_cache(self.root / "official", "test", 12)
        np.testing.assert_array_equal(cache.arrays["retrieval_embedding"][:len(saved)], saved)

    def test_synthetic_rankings_are_not_saturated(self):
        # Otherwise the exact-equality checks below would pass trivially.
        for result in self.results.values():
            for row in self.metrics(result, "hha"):
                self.assertGreater(row["mAP"], 0.2)
                self.assertLess(row["mAP"], 0.95)

    def test_all_approved_arms_run_and_nothing_else(self):
        expected = {arm["name"] for arm in PLAN["arms"] if arm["kind"] != "time_shuffle"}
        expected |= {"geodesic_time_shuffle/seed{}".format(seed) for seed in range(5)}
        for result in self.results.values():
            for direction in runner.DIRECTIONS:
                self.assertEqual(set(result["full"][direction]), expected)
                samples = {(row["queries"], row["evaluated_queries"], row["gallery"])
                           for row in result["full"][direction].values()}
                self.assertEqual(len(samples), 1)

    def test_zero_weight_reproduces_hha_exactly(self):
        plan = copy.deepcopy(PLAN)
        plan["calibration"]["fusion_weights"] = [0.0]
        for protocol in ("official", "extended"):
            result = self.run_plan(plan, protocol)
            for section in ("full", "valid_subset", "full_by_query_sampling"):
                for direction in runner.DIRECTIONS:
                    for row in result[section][direction].values():
                        self.assertEqual(row, result[section][direction]["hha"])

    def test_nonzero_fusion_uses_spectral_evidence(self):
        plan = copy.deepcopy(PLAN)
        plan["calibration"]["fusion_weights"] = [50.0]
        result = self.run_plan(plan, "official")
        for name in ("geodesic", "geodesic_time_domain", "geodesic_time_shuffle/seed0"):
            self.assertNotEqual(self.metrics(result, name), self.metrics(result, "hha"))
        distinct = {json.dumps(self.metrics(result, name)) for name in
                    ("geodesic", "geodesic_time_domain", "geodesic_time_shuffle/seed0", "geodesic_time_shuffle/seed1")}
        self.assertEqual(len(distinct), 4)

    def test_protocols_are_separate_and_labelled(self):
        official, extended = self.results["official"], self.results["extended"]
        self.assertTrue(official["label"].startswith("PRIMARY"))
        self.assertIn("not comparable", extended["label"])
        self.assertEqual(official["fallback"]["ir_to_rgb"]["invalid_queries"], 0)
        self.assertEqual(official["full"], official["valid_subset"])
        self.assertEqual((official["fallback"]["ir_to_rgb"]["queries"], extended["fallback"]["ir_to_rgb"]["queries"]),
                         (12, 16))
        self.assertEqual(extended["fallback"]["ir_to_rgb"]["invalid_queries"], 2)
        self.assertEqual(extended["valid_subset"]["ir_to_rgb"]["geodesic"]["queries"], 14)
        self.assertIn("none", extended["full_by_query_sampling"]["ir_to_rgb"]["geodesic"])
        with self.assertRaisesRegex(ValueError, "min_tracklet_length"):
            runner.run(PLAN, self.root / "train", self.root / "extended", "official", geometry=self.geometry)

    def test_invalid_queries_are_ranked_by_hha_alone(self):
        plan = copy.deepcopy(PLAN)
        plan["calibration"]["fusion_weights"] = [50.0]
        strata = self.run_plan(plan, "extended")["full_by_query_sampling"]
        for direction in runner.DIRECTIONS:
            for row in strata[direction].values():
                self.assertEqual(row["none"], strata[direction]["hha"]["none"])

    def test_results_are_deterministic_and_written_once(self):
        arguments = dict(train_cache=self.root / "train", test_cache=self.root / "official", protocol="official",
                         baseline_report=None, config=runner.DEFAULT_CONFIG)
        contents = []
        with patch.object(runner, "load_geometry", return_value=self.geometry):
            for name in ("first", "second"):
                args = SimpleNamespace(output_dir=str(self.root / name), **arguments)
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    runner.main(args)
                contents.append((self.root / name / "spectral_ablation_official.json").read_bytes())
        self.assertIn("PRIMARY", printed.getvalue())
        self.assertEqual(contents[0], contents[1])
        self.assertEqual(json.loads(contents[0]), json.loads(json.dumps(self.results["official"])))
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            runner.main(args)

    def test_calibration_ignores_test_labels_and_rejects_test_caches(self):
        official = load_feature_cache(self.root / "official", "test", 12)
        with self.assertRaisesRegex(ValueError, "training identities only"):
            runner.Calibrator(runner.TrackletSet(official), PLAN["calibration"])
        # Scrambling every test identity must leave every chosen constant unchanged.
        real_load = runner.load_feature_cache

        def scrambled(directory, split, minimum):
            cache = real_load(directory, split, minimum)
            if split == "test":
                for index, row in enumerate(cache.metadata):
                    row["pid"] = 900 + index % 3
            return cache

        with patch.object(runner, "load_feature_cache", scrambled):
            result = self.run_plan(PLAN, "official")
        self.assertNotEqual(result["full"], self.results["official"]["full"])
        for name, record in result["methods"].items():
            self.assertEqual(record["calibration"], self.results["official"]["methods"][name]["calibration"])

    def test_calibration_halves_are_disjoint_training_identities(self):
        calibrator = runner.Calibrator(
            runner.TrackletSet(load_feature_cache(self.root / "train", "train", 12)), PLAN["calibration"])
        self.assertFalse(calibrator.fit_ids & calibrator.selection_ids)
        self.assertEqual(len(calibrator.fit_ids | calibrator.selection_ids), 12)

    def test_baseline_report_is_cross_checked(self):
        report = {d: {m: self.results["official"]["full"][d]["hha"][m] for m in ("rank1", "mAP")}
                  for d in runner.DIRECTIONS}
        path = self.root / "baseline_report.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        self.assertEqual(max(self.run_plan(PLAN, "official", baseline_report=path)
                             ["baseline_report_difference"].values()), 0.0)
        report["ir_to_rgb"]["mAP"] += 0.05
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "does not reproduce"):
            self.run_plan(PLAN, "official", baseline_report=path)

    def test_test_extraction_refuses_a_limit(self):
        with self.assertRaisesRegex(RuntimeError, "feature_limit"):
            self.extract("limited", "--split", "test", "--feature_limit", "4")

    def test_plan_protocols_match_the_extractor(self):
        self.assertEqual({name: value["min_tracklet_length"] for name, value in PLAN["protocols"].items()},
                         PROTOCOL_MIN_LENGTH)


class CacheProvenanceTests(SyntheticCaches):
    def copy(self, name="official"):
        target = Path(tempfile.mkdtemp(dir=self.root)) / "cache"
        shutil.copytree(self.root / name, target)
        return target

    def edit_manifest(self, directory, change):
        path = directory / "cache_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        change(manifest)
        path.write_text(json.dumps(manifest), encoding="utf-8")

    def test_every_compatibility_field_is_enforced(self):
        train = load_feature_cache(self.root / "train", "train", 12)
        require_compatible(train, load_feature_cache(self.root / "official", "test", 12))
        fields = train.manifest["compatibility"]
        self.assertEqual(fields["checkpoint_sha256"], sha256_file(self.root / "best_model.pth"))
        self.assertEqual(set(fields), {"checkpoint_sha256", "feature_source_sha256", "vcm_info_sha256",
                                       "sequence_length", "image_size", "preprocessing", "frame_sampling"})
        for field in fields:
            directory = self.copy()
            self.edit_manifest(directory, lambda manifest: manifest["compatibility"].update({field: "other"}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "incompatible: " + field):
                require_compatible(train, load_feature_cache(directory, "test", 12))

    def test_partial_modified_mixed_and_legacy_caches_are_rejected(self):
        def append(directory):
            with open(directory / "chunk_000000.json", "a", encoding="utf-8") as handle:
                handle.write(" ")

        for message, damage in (
            ("did not finish", lambda d: (d / "cache_manifest.json").unlink()),
            ("modified", append),
            ("stale or mixed", lambda d: shutil.copy(d / "chunk_000000.npz", d / "chunk_000099.npz")),
            ("stale or mixed", lambda d: (d / "chunk_000001.npz").unlink()),
            ("predates provenance", lambda d: self.edit_manifest(d, lambda m: m.pop("compatibility"))),
        ):
            directory = self.copy()
            damage(directory)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                load_feature_cache(directory, "test", 12)

    def test_geometry_cache_adapter_reads_the_extended_manifest(self):
        try:
            from geometry.cache_adapter import load_tracklets
        except ImportError:
            self.skipTest("geometry package from research/geometry is not on this branch")
        for name in ("train", "official", "extended"):
            cache = load_feature_cache(self.root / name, "train" if name == "train" else "test",
                                       PROTOCOL_MIN_LENGTH["extended" if name == "extended" else "official"])
            records = load_tracklets(self.root / name, "hyperbolic_temporal")
            self.assertEqual([record.tracklet_id for record in records], [row["tracklet_id"] for row in cache.metadata])


if __name__ == "__main__":
    unittest.main()
