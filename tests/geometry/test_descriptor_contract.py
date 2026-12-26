import unittest
import numpy as np
from geometry.config import GeometryConfig
from geometry.descriptor import geometry_descriptor, transported_temporal_vectors
from geometry.poincare_numpy import expmap0


class DescriptorContractTests(unittest.TestCase):
    def setUp(self):
        tangent = np.zeros((4, 3)); tangent[:, 0] = [0, .1, .2, .3]
        self.hyper = expmap0(tangent).astype(np.float32); self.times = np.array([0., 1., 1., 4.])

    def test_fixed_float32_and_deterministic(self):
        config = GeometryConfig("poincare_ball", temporal_position_kind="frame_indices", descriptor="sampling_aware_geodesic_rate")
        first = geometry_descriptor(self.hyper, self.times, config); second = geometry_descriptor(self.hyper, self.times, config)
        self.assertEqual(first.dtype, np.float32); self.assertEqual(first.shape, (6,)); self.assertTrue(np.array_equal(first, second))
        vectors, positions = transported_temporal_vectors(self.hyper, self.times, config)
        self.assertEqual(vectors.shape, (2, 3)); self.assertTrue(np.all(np.diff(positions) > 0))

    def test_controls_and_invalid_inputs(self):
        euclidean = np.zeros((4, 3), dtype=np.float32); config = GeometryConfig("euclidean_cls", temporal_position_kind="sample_order", descriptor="euclidean_displacement")
        self.assertTrue(np.array_equal(geometry_descriptor(euclidean, None, config), np.zeros(6, dtype=np.float32)))
        with self.assertRaises(ValueError): geometry_descriptor(euclidean.astype(np.float64), None, config)
        with self.assertRaises(ValueError): geometry_descriptor(euclidean[0], None, config)
        with self.assertRaises(ValueError): geometry_descriptor(euclidean, np.array([0., np.nan, 2., 3.]), config)
        with self.assertRaises(ValueError): GeometryConfig("poincare_ball", curvature=.5, temporal_position_kind="sample_order").validate()
        for curvature in (True, False):
            with self.subTest(curvature=curvature), self.assertRaises(ValueError):
                GeometryConfig("poincare_ball", curvature=curvature, temporal_position_kind="sample_order").validate()
        with self.assertRaises(ValueError): GeometryConfig("unknown", temporal_position_kind="sample_order").validate()
