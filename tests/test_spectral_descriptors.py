import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

# Load the new module directly so the legacy tools package's eager torchvision
# import does not prevent these dependency-light descriptor tests from running.
MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "spectral_descriptors.py"
SPEC = importlib.util.spec_from_file_location("geo_spectral_descriptors", MODULE_PATH)
spectral = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = spectral
SPEC.loader.exec_module(spectral)

SpectralConfig = spectral.SpectralConfig
spectral_descriptor = spectral.spectral_descriptor
spectral_descriptors_batch = spectral.spectral_descriptors_batch


def f32(values):
    return np.asarray(values, dtype=np.float32)


class SpectralDescriptorTests(unittest.TestCase):
    def test_euclidean_chronological_sequence_has_expected_dc_rate(self):
        config = SpectralConfig(num_frequencies=1)
        descriptor = spectral_descriptor(
            f32([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]]),
            np.asarray([0.0, 1.0, 3.0], dtype=np.float64),
            config,
        )
        np.testing.assert_allclose(descriptor, np.asarray([1.0, 0.0], dtype=np.float32))

    def test_sampling_aware_frequency_uses_irregular_interval_midpoints(self):
        features = f32([[0.0], [2.0], [3.0], [7.0]])
        timestamps = np.asarray([0.0, 1.0, 3.0, 6.0], dtype=np.float64)
        uniform = spectral_descriptor(
            features, timestamps, SpectralConfig(num_frequencies=2)
        )
        aware = spectral_descriptor(
            features,
            timestamps,
            SpectralConfig(num_frequencies=2, frequency_mode="sampling_aware"),
        )
        self.assertEqual(uniform.shape, aware.shape)
        self.assertFalse(np.array_equal(uniform, aware))

    def test_uniform_timestamps_make_phase_modes_and_estimators_agree(self):
        features = f32([[0.0], [1.0], [3.0], [2.0]])
        timestamps = np.arange(4, dtype=np.float64)
        outputs = [
            spectral_descriptor(
                features,
                timestamps,
                SpectralConfig(
                    frequency_mode=frequency_mode,
                    fourier_estimator=estimator,
                    num_frequencies=2,
                ),
            )
            for frequency_mode in ("uniform", "sampling_aware")
            for estimator in ("duration_weighted", "equal_interval")
        ]
        for output in outputs[1:]:
            np.testing.assert_allclose(output, outputs[0], atol=1e-7)

    def test_duration_weighting_matches_time_average_and_equal_interval_control(self):
        features = f32([[0.0], [2.0], [4.0]])
        timestamps = np.asarray([0.0, 1.0, 3.0], dtype=np.float64)
        weighted = spectral_descriptor(
            features,
            timestamps,
            SpectralConfig(num_frequencies=2, fourier_estimator="duration_weighted"),
        )
        equal = spectral_descriptor(
            features,
            timestamps,
            SpectralConfig(num_frequencies=2, fourier_estimator="equal_interval"),
        )
        np.testing.assert_allclose(weighted, np.asarray([4.0 / 3.0, 0.0]), atol=1e-7)
        np.testing.assert_allclose(equal, np.asarray([1.5, 0.5]), atol=1e-7)

    def test_mixed_repeated_and_positive_intervals_have_zero_measure(self):
        features = f32([[0.0], [2.0], [4.0]])
        timestamps = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        for estimator in ("duration_weighted", "equal_interval"):
            repeated = spectral_descriptor(
                features,
                timestamps,
                SpectralConfig(num_frequencies=2, fourier_estimator=estimator),
            )
            with self.subTest(estimator=estimator):
                np.testing.assert_allclose(
                    repeated, np.asarray([2.0, 0.0], dtype=np.float32)
                )

    def test_zero_duration_interval_does_not_shift_valid_interval_phases(self):
        original_features = f32([[0.0], [1.0], [3.0], [2.0]])
        repeated_features = f32([[0.0], [1.0], [1.0], [3.0], [2.0]])
        original_times = np.asarray([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
        repeated_times = np.asarray([0.0, 1.0, 1.0, 2.0, 3.0], dtype=np.float64)
        for frequency_mode in ("uniform", "sampling_aware"):
            for estimator in ("duration_weighted", "equal_interval"):
                config = SpectralConfig(
                    frequency_mode=frequency_mode,
                    fourier_estimator=estimator,
                    num_frequencies=3,
                )
                with self.subTest(frequency_mode=frequency_mode, estimator=estimator):
                    np.testing.assert_allclose(
                        spectral_descriptor(original_features, original_times, config),
                        spectral_descriptor(repeated_features, repeated_times, config),
                        atol=1e-7,
                    )

    def test_entirely_repeated_timestamps_are_rejected(self):
        for features, timestamps in (
            (f32([[0.0], [1.0]]), np.asarray([2.0, 2.0], dtype=np.float64)),
            (f32([[0.0]]), np.asarray([2.0], dtype=np.float64)),
        ):
            with (
                self.subTest(length=len(features)),
                self.assertRaisesRegex(ValueError, "positive-duration"),
            ):
                spectral_descriptor(features, timestamps, SpectralConfig())

    def test_non_monotonic_timestamps_are_rejected_without_reordering(self):
        with self.assertRaisesRegex(ValueError, "chronological"):
            spectral_descriptor(
                f32([[0.0], [1.0], [2.0]]),
                np.asarray([0.0, 2.0, 1.0], dtype=np.float64),
                SpectralConfig(),
            )

    def test_constant_features_produce_zero_descriptor(self):
        descriptor = spectral_descriptor(
            f32([[3.0, -2.0]] * 5), None, SpectralConfig(num_frequencies=3)
        )
        self.assertTrue(np.array_equal(descriptor, np.zeros(6, dtype=np.float32)))

    def test_one_frame_is_rejected_without_a_positive_duration(self):
        with self.assertRaisesRegex(ValueError, "positive-duration"):
            spectral_descriptor(f32([[4.0, 5.0]]), None, SpectralConfig())

    def test_two_frames_have_defined_rate_and_fixed_frequency_count(self):
        descriptor = spectral_descriptor(
            f32([[1.0], [5.0]]),
            np.asarray([0.0, 2.0], dtype=np.float64),
            SpectralConfig(num_frequencies=4, reference_sequence_length=9),
        )
        np.testing.assert_allclose(
            descriptor, np.asarray([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
        )

    def test_repeated_timestamps_do_not_add_frequency_information(self):
        descriptor = spectral_descriptor(
            f32([[0.0], [1.0], [1.0], [3.0]]),
            np.asarray([0.0, 1.0, 1.0, 2.0], dtype=np.float64),
            SpectralConfig(num_frequencies=3, reference_sequence_length=6),
        )
        self.assertEqual(descriptor.shape, (3,))
        self.assertEqual(float(descriptor[2]), 0.0)

    def test_descriptor_dimension_is_independent_of_sequence_length(self):
        config = SpectralConfig(num_frequencies=5, reference_sequence_length=12)
        dimensions = {
            spectral_descriptor(
                f32(np.arange(length * 3).reshape(length, 3)), None, config
            ).size
            for length in (2, 4, 9)
        }
        self.assertEqual(dimensions, {15})

    def test_frequency_grid_rejects_redundant_reference_harmonics(self):
        with self.assertRaisesRegex(ValueError, "independent uniform-grid bins"):
            SpectralConfig(num_frequencies=4, reference_sequence_length=6)

    def test_short_sequences_zero_fill_unresolved_harmonics_without_padding(self):
        config = SpectralConfig.hha_compatible()
        two_frames = spectral_descriptor(
            f32([[0.0], [2.0]]),
            np.asarray([0.0, 1.0], dtype=np.float64),
            config,
        )
        three_frames = spectral_descriptor(
            f32([[0.0], [1.0], [0.0]]),
            np.asarray([0.0, 1.0, 2.0], dtype=np.float64),
            config,
        )
        np.testing.assert_allclose(two_frames, np.asarray([2.0, 0.0, 0.0]))
        np.testing.assert_allclose(three_frames, np.asarray([0.0, 1.0, 0.0]))

    def test_output_is_finite_float32_and_deterministic(self):
        features = f32([[0.0, 1.0], [1e20, -1e20], [2e20, -2e20]])
        config = SpectralConfig(
            num_frequencies=4, reference_sequence_length=9, normalization="l2"
        )
        first = spectral_descriptor(features, None, config)
        second = spectral_descriptor(features, None, config)
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, second)

    def test_float32_output_overflow_is_reported(self):
        features = f32([[-np.finfo(np.float32).max], [np.finfo(np.float32).max]])
        with self.assertRaisesRegex(
            FloatingPointError, "represented as finite float32"
        ):
            spectral_descriptor(features, None, SpectralConfig(num_frequencies=1))

    def test_l2_normalization_is_stable_and_zero_safe(self):
        config = SpectralConfig(num_frequencies=2, normalization="l2")
        nonzero = spectral_descriptor(f32([[0.0], [2.0]]), None, config)
        zero = spectral_descriptor(f32([[1.0], [1.0]]), None, config)
        self.assertAlmostEqual(float(np.linalg.norm(nonzero)), 1.0, places=6)
        np.testing.assert_array_equal(zero, np.zeros(2, dtype=np.float32))

    def test_l2_normalization_preserves_signed_coefficients(self):
        # Negative-only and mixed-sign cases: the largest signed value is not the scale.
        for features in ([[5.0], [0.0]], [[0.0], [-7.0], [-6.0], [-9.0]]):
            raw, normalized = (
                spectral_descriptor(
                    f32(features),
                    None,
                    SpectralConfig(
                        coefficient_representation="real_imag", normalization=mode
                    ),
                )
                for mode in ("none", "l2")
            )
            with self.subTest(features=features):
                self.assertLess(raw[0], 0.0)
                self.assertAlmostEqual(float(np.linalg.norm(normalized)), 1.0, places=6)
                np.testing.assert_array_equal(np.sign(normalized), np.sign(raw))
                np.testing.assert_allclose(
                    normalized, raw / np.linalg.norm(raw), rtol=1e-6
                )

    def test_serializable_configuration_round_trips_through_json(self):
        import json

        config = SpectralConfig(
            representation="geodesic",
            frequency_mode="sampling_aware",
            num_frequencies=7,
            reference_sequence_length=13,
            fourier_estimator="equal_interval",
            coefficient_representation="real_imag",
            curvature=0.5,
            normalization="l2",
        )
        self.assertEqual(json.loads(json.dumps(config.to_dict())), config.to_dict())

    def test_invalid_feature_shapes_types_and_values_are_rejected(self):
        config = SpectralConfig()
        for values in (
            np.ones(3, dtype=np.float32),
            np.ones((0, 2), dtype=np.float32),
            np.ones((2, 0), dtype=np.float32),
        ):
            with self.subTest(shape=values.shape), self.assertRaises(ValueError):
                spectral_descriptor(values, None, config)
        with self.assertRaises(TypeError):
            spectral_descriptor(np.ones((2, 2), dtype=np.float64), None, config)
        with self.assertRaises(ValueError):
            spectral_descriptor(f32([[0.0], [np.nan]]), None, config)

    def test_invalid_timestamps_are_rejected(self):
        features = f32([[0.0], [1.0]])
        config = SpectralConfig()
        for timestamps in (
            np.asarray([0.0]),
            np.asarray([0.0, np.inf]),
            np.asarray([0.0, np.nan]),
        ):
            with self.subTest(timestamps=timestamps), self.assertRaises(ValueError):
                spectral_descriptor(features, timestamps, config)

    def test_invalid_configuration_is_rejected(self):
        for kwargs in (
            {"representation": "unknown"},
            {"frequency_mode": "unknown"},
            {"num_frequencies": 0},
            {"num_frequencies": 1.5},
            {"num_frequencies": 4, "reference_sequence_length": 6},
            {"reference_sequence_length": 1},
            {"fourier_estimator": "unknown"},
            {"coefficient_representation": "complex"},
            {"curvature": 0.0},
            {"curvature": np.inf},
            {"normalization": "mean"},
        ):
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaises((TypeError, ValueError)),
            ):
                SpectralConfig(**kwargs)

    def test_hha_preset_fixes_curvature_at_one(self):
        self.assertEqual(SpectralConfig.hha_compatible().curvature, 1.0)
        with self.assertRaisesRegex(ValueError, "requires curvature 1.0"):
            SpectralConfig.hha_compatible(curvature=0.5)

    def test_custom_curvature_uses_its_own_ball_radius(self):
        config = SpectralConfig(
            representation="origin_tangent", curvature=0.25, num_frequencies=1
        )
        descriptor = spectral_descriptor(
            f32([[1.0], [1.5]]),
            np.asarray([0.0, 1.0], dtype=np.float64),
            config,
        )
        self.assertTrue(np.isfinite(descriptor).all())
        with self.assertRaisesRegex(ValueError, "strictly inside"):
            spectral_descriptor(f32([[2.0], [1.5]]), None, config)

    def test_hyperbolic_origin_tangent_and_geodesic_modes_are_finite(self):
        points = f32([[0.1, 0.0], [0.0, 0.2], [-0.1, 0.05]])
        timestamps = np.asarray([0.0, 1.0, 2.0], dtype=np.float64)
        for representation in ("origin_tangent", "geodesic"):
            with self.subTest(representation=representation):
                descriptor = spectral_descriptor(
                    points,
                    timestamps,
                    SpectralConfig(representation=representation, num_frequencies=3),
                )
                self.assertEqual(descriptor.shape, (6,))
                self.assertTrue(np.isfinite(descriptor).all())

    def test_hyperbolic_boundary_is_rejected_and_near_boundary_is_finite(self):
        near_boundary = f32([[np.nextafter(np.float32(1.0), np.float32(0.0))]])
        timestamps = np.asarray([0.0, 1.0], dtype=np.float64)
        for representation in ("origin_tangent", "geodesic"):
            config = SpectralConfig(representation=representation, num_frequencies=1)
            with self.subTest(representation=representation):
                with self.assertRaisesRegex(ValueError, "strictly inside"):
                    spectral_descriptor(f32([[1.0], [0.5]]), timestamps, config)
                descriptor = spectral_descriptor(
                    np.concatenate((near_boundary, f32([[0.5]]))),
                    timestamps,
                    config,
                )
                self.assertTrue(np.isfinite(descriptor).all())

    def test_hyperbolic_constant_and_one_frame_behavior(self):
        points = f32([[0.2, -0.1]] * 3)
        descriptor = spectral_descriptor(
            points,
            None,
            SpectralConfig(representation="geodesic", num_frequencies=2),
        )
        np.testing.assert_array_equal(descriptor, np.zeros(4, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "positive-duration"):
            spectral_descriptor(
                points[:1],
                None,
                SpectralConfig(representation="geodesic", num_frequencies=2),
            )

    def test_batched_results_match_individual_results_with_shared_timestamps(self):
        features = f32([[[0.0], [1.0], [2.0]], [[2.0], [1.0], [0.0]]])
        timestamps = np.asarray([0.0, 1.0, 3.0], dtype=np.float64)
        config = SpectralConfig(num_frequencies=3, frequency_mode="sampling_aware")
        batched = spectral_descriptors_batch(features, timestamps, config)
        individual = np.stack(
            [spectral_descriptor(row, timestamps, config) for row in features]
        )
        np.testing.assert_array_equal(batched, individual)
        self.assertEqual(batched.shape, (2, 3))

    def test_batched_results_accept_per_item_timestamps(self):
        features = f32([[[0.0], [1.0]], [[0.0], [2.0]]])
        timestamps = np.asarray([[0.0, 1.0], [0.0, 2.0]], dtype=np.float64)
        config = SpectralConfig(num_frequencies=2)
        batched = spectral_descriptors_batch(features, timestamps, config)
        np.testing.assert_allclose(batched[:, 0], np.asarray([1.0, 1.0]))
        np.testing.assert_array_equal(batched[:, 1], np.zeros(2))
        self.assertEqual(batched.shape, (2, 2))

    def test_real_imag_representation_retains_phase_lost_by_magnitude(self):
        timestamps = np.asarray([0.0, 1.0, 2.0], dtype=np.float64)
        first = f32([[0.0], [1.0], [1.0]])
        shifted = f32([[0.0], [0.0], [1.0]])
        magnitude_config = SpectralConfig(num_frequencies=2)
        phase_config = SpectralConfig(
            num_frequencies=2, coefficient_representation="real_imag"
        )
        first_magnitude = spectral_descriptor(first, timestamps, magnitude_config)
        shifted_magnitude = spectral_descriptor(shifted, timestamps, magnitude_config)
        first_phase = spectral_descriptor(first, timestamps, phase_config)
        shifted_phase = spectral_descriptor(shifted, timestamps, phase_config)
        np.testing.assert_allclose(first_magnitude, shifted_magnitude)
        self.assertEqual(first_phase.size, 2 * first_magnitude.size)
        self.assertFalse(np.array_equal(first_phase, shifted_phase))

    def test_invalid_batch_shapes_and_timestamps_are_rejected(self):
        config = SpectralConfig()
        with self.assertRaises(ValueError):
            spectral_descriptors_batch(f32([[0.0], [1.0]]), None, config)
        features = f32([[[0.0], [1.0]], [[1.0], [2.0]]])
        with self.assertRaises(ValueError):
            spectral_descriptors_batch(features, np.asarray([0.0, 1.0, 2.0]), config)
        with self.assertRaises(ValueError):
            spectral_descriptors_batch(features, np.zeros((2, 3)), config)


if __name__ == "__main__":
    unittest.main()
