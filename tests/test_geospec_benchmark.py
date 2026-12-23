import argparse
import json
import os
import tempfile
import unittest

import numpy as np
import torch

from geospec_benchmark import (BASELINE, CURVATURE, PRIMARY, TANGENT_CONTROL,
                               TIME_CONTROL, bootstrap_difference, decision, expmap0,
                               descriptor_set, inner, load_cache, logmap, logmap0, main, ptransp,
                               query_metrics, split_identities, validate_hyperbolic)
from model_hyperbolic_poincare.manifolds.poincare import PoincareBall
from tools.eval_metrics import evaluate_vcm


class GeoSpecMathTests(unittest.TestCase):
    def test_numpy_operations_match_hha_poincare(self):
        manifold, c = PoincareBall(), torch.tensor(1.0, dtype=torch.float64)
        x = expmap0(np.asarray([[.1, .0], [.03, -.08]]))
        y = expmap0(np.asarray([[.0, .12], [-.04, .07]]))
        tx, ty = torch.tensor(x), torch.tensor(y)
        self.assertTrue(np.allclose(logmap(x, y), manifold.logmap(tx, ty, c).numpy(), atol=1e-11))
        vector = logmap(x, y)
        self.assertTrue(np.allclose(ptransp(x, np.zeros_like(x), vector), manifold.ptransp(tx, torch.zeros_like(tx), torch.tensor(vector), c).numpy(), atol=1e-11))

    def test_transport_geometry_and_stability(self):
        radial = expmap0(np.asarray([[.1, 0.], [.2, 0.]]))
        non_radial = expmap0(np.asarray([[.1, .0], [0., .2]]))
        for path in (radial, non_radial):
            displacement = logmap(path[:1], path[1:])
            at_zero = ptransp(path[:1], np.zeros_like(path[:1]), displacement)
            returned = ptransp(np.zeros_like(path[:1]), path[:1], at_zero)
            self.assertAlmostEqual(float(inner(path[:1], displacement, displacement)[0]), float(inner(np.zeros_like(path[:1]), at_zero, at_zero)[0]), places=10)
            self.assertTrue(np.allclose(returned, displacement, atol=1e-10))
        point = expmap0(np.asarray([[8.0, 0.0]]))
        validate_hyperbolic(point)
        self.assertTrue(np.isfinite(logmap0(point)).all())
        self.assertTrue(np.allclose(logmap(point, point), 0, atol=1e-12))

    def test_identity_split_and_paired_bootstrap(self):
        dev, val = split_identities(range(10), 1103)
        self.assertFalse(dev & val)
        candidate = {pid: .8 for pid in range(6)}
        baseline = {pid: .7 for pid in range(6)}
        mean, low, high, count = bootstrap_difference(candidate, baseline, 1, 100)
        self.assertEqual(count, 6); self.assertGreater(mean, 0); self.assertGreater(low, 0); self.assertGreater(high, 0)

    def test_official_metric_parity_and_camera_filtering(self):
        scores = np.asarray([[10., 2., 1.]])
        query = [{"pid": 1, "camera": 0}]
        gallery = [{"pid": 1, "camera": 0}, {"pid": 1, "camera": 1}, {"pid": 2, "camera": 1}]
        identity, rows, skipped = query_metrics(scores, query, gallery)
        cmc, mean_ap = evaluate_vcm(-scores, np.asarray([1]), np.asarray([1, 1, 2]), np.asarray([0]), np.asarray([0, 1, 1]))
        self.assertEqual(skipped, 0); self.assertEqual(rows[0][1:], (float(cmc[0]), float(mean_ap)))
        self.assertEqual(tuple(identity[1]), (1., 1.))

    def test_repeated_sample_positions_are_excluded_not_clamped(self):
        record = {"frame_cls": np.zeros((6, 2)), "hyperbolic_temporal": np.zeros((6, 2)),
                  "retrieval_embedding": np.zeros(4), "tracklet_id": "repeated",
                  "sampled_frame_indices": [0, 1, 1, 2, 3, 4]}
        descriptors, _, unique, zero_intervals = descriptor_set(record)
        self.assertFalse(unique); self.assertEqual(zero_intervals, 1)
        self.assertTrue(np.isfinite(descriptors["sampling_aware_geodesic_fft"]).all())

    def test_decision_requires_every_predefined_criterion(self):
        rows, comparisons = [], []
        for seed in (1103, 2203, 3303):
            for method, directional in ((PRIMARY, .8), (BASELINE, .78)):
                rows.append({"split_seed": seed, "subset": "all_tracklets", "method": method,
                             "official_ir_to_rgb_map": directional, "official_rgb_to_ir_map": directional})
            for reference in (BASELINE, TANGENT_CONTROL, TIME_CONTROL):
                comparisons.append({"split_seed": seed, "reference": reference, "mean_difference": .02, "ci_low": .01, "ci_high": .03})
        self.assertEqual(decision(rows, comparisons)[0], "GO")
        comparisons[0]["ci_low"] = -.001
        self.assertNotEqual(decision(rows, comparisons)[0], "GO")

    def test_synthetic_end_to_end_cache_is_not_research_evidence(self):
        """Synthetic values only validate protocol/output paths; no result is asserted as scientific."""
        with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryDirectory() as output:
            metadata, frames, hyp, embedding = [], [], [], []
            for pid in range(8):
                for modality in (0, 1):
                    metadata.append({"pid": pid, "modality": modality, "camera": modality,
                                     "tracklet_id": "{}:{}".format(pid, modality),
                                     "sampled_frame_indices": [0, 2, 4, 6, 8, 10]})
                    frame = np.zeros((6, 768)); frame[:, pid] = 1 + modality * .01; frames.append(frame)
                    tangent = np.zeros((6, 768)); tangent[:, pid] = np.linspace(0, .1, 6); hyp.append(expmap0(tangent))
                    vector = np.zeros(1536); vector[pid] = 1; embedding.append(vector)
            np.savez(os.path.join(cache, "chunk_000000.npz"), frame_cls=np.asarray(frames), hyperbolic_temporal=np.asarray(hyp), retrieval_embedding=np.asarray(embedding))
            with open(os.path.join(cache, "chunk_000000.json"), "w", encoding="utf-8") as handle: json.dump(metadata, handle)
            manifest = {"format_version": "hha_diagnostic_cache_v2", "checkpoint_sha256": "synthetic-test-only", "dataset_split": "train", "sequence_length": 6, "chunks": ["chunk_000000.npz"], "extraction": {"dataset": "synthetic", "batch_size": 16, "feature_limit": None}}
            with open(os.path.join(cache, "cache_manifest.json"), "w", encoding="utf-8") as handle: json.dump(manifest, handle)
            records, source, _ = load_cache(cache)
            self.assertEqual(source, "sampled_frame_indices"); self.assertEqual(len(records), 16)
            main(argparse.Namespace(cache_dir=cache, output_dir=output, timestamp_sidecar=None, bootstrap_iterations=10))
            for name in ("results.csv", "results.json", "comparison_map.svg", "hypothesis_report.md"):
                self.assertTrue(os.path.exists(os.path.join(output, name)))
            with open(os.path.join(output, "results.json"), encoding="utf-8") as handle: result = json.load(handle)
            self.assertIn("paired_identity_comparisons", result)
            self.assertIn(result["assessment"], ("GO", "INCONCLUSIVE", "NO-GO"))


if __name__ == "__main__":
    unittest.main()
