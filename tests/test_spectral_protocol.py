import tempfile
import unittest
import weakref
from pathlib import Path

import numpy as np

from tools.eval_metrics import evaluate_vcm
from tools.spectral_protocol import (
    FusionCalibration,
    evaluate_protocols,
    fallback_distribution,
    fuse_scores,
    retrieval_metrics,
    sampling_class,
    vcm_test_census,
)


def side(pids, camera, valid, sampling=None):
    count = len(pids)
    return {"pids": np.asarray(pids), "cameras": np.full(count, camera), "valid": np.asarray(valid, dtype=bool),
            "sampling": np.asarray(sampling or ["uniform" if flag else "none" for flag in valid])}


class SpectralProtocolTests(unittest.TestCase):
    def test_fallback_pairs_equal_hha_exactly(self):
        rng = np.random.default_rng(0)
        base, descriptor = rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
        fused = fuse_scores(base, descriptor, [1, 0, 1], [1, 1, 0, 1], FusionCalibration(0.5, 2.0, 0.1, 0.3))
        np.testing.assert_array_equal(fused[1], base[1])
        np.testing.assert_array_equal(fused[:, 2], base[:, 2])
        np.testing.assert_allclose(fused[0, 0], base[0, 0] + 0.5 * 2.0 * (descriptor[0, 0] - 0.1) / 0.3)

    def test_both_protocols_keep_identical_samples_per_method(self):
        ir = side([1, 2, 3], 0, [True, True, False], ["uniform", "nonuniform", "none"])
        rgb = side([1, 2, 3, 3], 1, [True, True, True, False])
        base = np.asarray([[0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1.0]])
        perfect = np.asarray([[9, 0, 0, 0], [0, 9, 0, 0], [0, 0, 0, 0.0]])
        report = evaluate_protocols(base, [("spectral", perfect, FusionCalibration(1.0, 1.0, 0.0, 1.0))], ir, rgb)
        full, subset = report["full"]["ir_to_rgb"], report["valid_subset"]["ir_to_rgb"]
        self.assertEqual((full["hha"]["queries"], full["hha"]["gallery"]), (3, 4))
        self.assertAlmostEqual(full["hha"]["rank1"], 2 / 3, places=6)
        self.assertAlmostEqual(full["spectral"]["rank1"], 1.0, places=6)
        for name in ("hha", "spectral"):
            self.assertEqual((subset[name]["queries"], subset[name]["gallery"]), (2, 3))
            self.assertEqual(report["valid_subset"]["rgb_to_ir"][name]["evaluated_queries"], 2)
        strata = report["full_by_query_sampling"]["ir_to_rgb"]["hha"]
        self.assertEqual(set(strata), {"none", "nonuniform", "uniform"})
        self.assertEqual(strata["nonuniform"]["gallery"], 4)

    def test_metrics_are_bit_identical_to_hha_evaluator(self):
        rng = np.random.default_rng(1)
        for decimals in (12, 1, 0):  # 1 and 0 force many tied scores
            for _ in range(10):
                query, gallery = ({"pids": rng.integers(0, 25, size), "cameras": rng.integers(0, 4, size)}
                                  for size in (60, 210))
                scores = np.round(rng.normal(size=(60, 210)), decimals)
                for matrix, first, second in ((scores, query, gallery), (scores.T, gallery, query)):
                    cmc, mean_ap = evaluate_vcm(-matrix, first["pids"], second["pids"],
                                                first["cameras"], second["cameras"])
                    actual = retrieval_metrics(matrix, first, second)
                    self.assertEqual(actual["mAP"], float(mean_ap))
                    self.assertEqual(actual["cmc"], {str(k): float(cmc[k - 1]) for k in (1, 5, 10, 20)})

    def test_distribution_separates_roles_and_evaluable_queries(self):
        report = fallback_distribution(side([1, 9], 0, [True, False]), side([1, 1, 2], 1, [False, True, True]))
        self.assertEqual(report["ir_to_rgb"]["invalid_queries"], 1)
        self.assertEqual(report["ir_to_rgb"]["invalid_queries_evaluated"], 0)
        self.assertEqual(report["ir_to_rgb"]["invalid_gallery"], 1)
        self.assertEqual(report["rgb_to_ir"]["invalid_queries_evaluated"], 1)
        self.assertAlmostEqual(report["ir_to_rgb"]["fallback_pair_fraction"], 1 - 0.5 * 2 / 3)

    def test_only_one_method_is_held_in_memory(self):
        sides = side([1, 2], 0, [True, True]), side([1, 2], 1, [True, True])
        released = []

        def methods():
            previous = None
            for name in ("a", "b", "c"):
                released.append(previous is None or previous() is None)
                scores = np.eye(2)
                previous = weakref.ref(scores)
                yield name, scores, FusionCalibration(1.0, 1.0, 0.0, 1.0)
                del scores

        evaluate_protocols(np.eye(2), methods(), *sides)
        self.assertEqual(released, [True, True, True])

    def test_sampling_class(self):
        for positions, expected in (([0, 0, 0], "none"), ([0, 2, 4, 4], "uniform"), ([0, 2, 3], "nonuniform")):
            self.assertEqual(sampling_class(positions), expected)

    def test_census_applies_the_length_rule_and_direction_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "track_test_info.txt").write_text(
                "1 1 1 5 1\n1 2 13 5 1\n2 14 14 5 2\n2 15 38 5 2\n", encoding="utf-8")
            Path(directory, "query_IDX.txt").write_text("1 2\n", encoding="utf-8")
            official, extended = (vcm_test_census(directory, length) for length in (12, 1))
        self.assertEqual((official["tracklets"], official["excluded_by_length"]), (2, 2))
        self.assertEqual(official["fallback"]["ir_to_rgb"]["invalid_queries"], 0)
        self.assertEqual(extended["fallback"]["ir_to_rgb"]["invalid_queries"], 1)
        self.assertEqual(extended["fallback"]["rgb_to_ir"]["invalid_queries_evaluated"], 1)


if __name__ == "__main__":
    unittest.main()
