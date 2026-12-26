import tempfile
import unittest
import numpy as np

from fixtures.geometry.generate_fixture import generate
from geometry.cache_adapter import load_tracklets
from geometry.config import GeometryConfig
from geometry.descriptor import geometry_descriptor
from geometry.descriptor import transported_temporal_vectors
from tools.spectral_intervals import IntervalSpectralConfig, geometry_v1_intervals, interval_spectral_descriptor


class IntegrationSmokeTests(unittest.TestCase):
    def test_synthetic_v2_streams_share_positions_and_descriptor(self):
        with tempfile.TemporaryDirectory() as directory:
            generate(directory); hyper = load_tracklets(directory, "hyperbolic_temporal"); frames = load_tracklets(directory, "frame_cls")
            by_id = {item.tracklet_id: item for item in frames}; record = hyper[1]; baseline = by_id[record.tracklet_id]
            self.assertTrue(np.array_equal(record.temporal_positions, baseline.temporal_positions))
            self.assertEqual(record.pid, baseline.pid); self.assertEqual(record.representation, "poincare_ball")
            descriptor = geometry_descriptor(record.features, record.temporal_positions, GeometryConfig(record.representation, curvature=record.curvature, temporal_position_kind=record.temporal_position_kind, descriptor="sampling_aware_geodesic_rate"))
            control = geometry_descriptor(baseline.features, baseline.temporal_positions, GeometryConfig(baseline.representation, temporal_position_kind=baseline.temporal_position_kind, descriptor="euclidean_displacement"))
            self.assertEqual(descriptor.shape, (8,)); self.assertEqual(control.shape, (8,)); self.assertTrue(np.isfinite(descriptor).all())
            intervals = geometry_v1_intervals(
                record.features, record.temporal_positions,
                GeometryConfig(record.representation, curvature=record.curvature,
                               temporal_position_kind=record.temporal_position_kind,
                               descriptor="sampling_aware_geodesic_rate"),
                transported_temporal_vectors)
            spectral = interval_spectral_descriptor(intervals, IntervalSpectralConfig())
            self.assertTrue(spectral.valid); self.assertEqual(spectral.descriptor.shape, (12,))
