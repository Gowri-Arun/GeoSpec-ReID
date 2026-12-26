import unittest
import numpy as np
from geometry.config import GeometryConfig
from geometry.descriptor import geometry_descriptor
from geometry.poincare_numpy import expmap0


class GeometryControlsTests(unittest.TestCase):
    def test_nonuniform_and_reverse_controls_differ(self):
        tangent = np.zeros((4, 2)); tangent[:, 0] = [0, .1, .3, .6]; features = expmap0(tangent).astype(np.float32); times = np.array([0., 1., 3., 10.])
        normal = geometry_descriptor(features, times, GeometryConfig("poincare_ball", temporal_position_kind="timestamps", descriptor="sampling_aware_geodesic_rate"))
        reverse = geometry_descriptor(features, times, GeometryConfig("poincare_ball", temporal_position_kind="timestamps", descriptor="reversed_temporal_order"))
        self.assertFalse(np.allclose(normal, reverse))

    def test_all_duplicate_intervals_rejected(self):
        data = np.zeros((3, 2), dtype=np.float32)
        config = GeometryConfig("euclidean_cls", temporal_position_kind="frame_indices", descriptor="euclidean_displacement")
        with self.assertRaisesRegex(ValueError, "no positive-duration"):
            geometry_descriptor(data, np.array([1., 1., 1.]), config)
