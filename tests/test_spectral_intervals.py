import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.spectral_descriptors import SpectralConfig, spectral_descriptor
from tools.spectral_intervals import (
    GEOMETRY_V1_VALUE_KINDS,
    IntervalSpectralConfig,
    NoValidIntervalError,
    TemporalIntervals,
    geometry_v1_intervals,
    interval_spectral_descriptor,
    intervals_from_geometry_v1,
    matched_time_domain_descriptor,
    shuffle_intervals,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests/fixtures/geometry_v1_vectors.json").read_text(encoding="utf-8"))
IRREGULAR = np.asarray([0.0, 1.0, 3.0, 4.0, 8.0, 9.0])


def displacements(values, positions):
    return TemporalIntervals.from_positions(values, positions, "displacement")


def geometry_config(descriptor, **overrides):
    fields = dict(descriptor=descriptor, descriptor_version="geometry-v1",
                  duplicate_policy="drop_zero_duration", temporal_position_kind="frame_indices")
    return SimpleNamespace(**dict(fields, **overrides))


def coefficients(intervals, **overrides):
    return interval_spectral_descriptor(intervals, IntervalSpectralConfig(**overrides)).coefficients


class FormulaTests(unittest.TestCase):
    def test_exact_matches_independent_quadrature(self):
        rng = np.random.default_rng(0)
        nodes, weights = np.polynomial.legendre.leggauss(40)
        for _ in range(100):
            count = int(rng.integers(4, 12))
            times = np.cumsum(np.r_[rng.uniform(-50, 50), rng.exponential(1, count) + 1e-3])
            q = rng.normal(size=(count, 3))
            span = times[-1] - times[0]
            expected = np.zeros((3, 3), dtype=complex)
            for left, right, value in zip(times[:-1], times[1:], q):
                points = (left + right) / 2 + (right - left) / 2 * nodes
                phase = np.exp(-2j * np.pi * np.outer(np.arange(3), points - times[0]) / span)
                expected += np.outer(phase @ weights / 2, value) / span
            np.testing.assert_allclose(coefficients(displacements(q, times)), expected, atol=1e-10)

    def test_constant_rate_is_pure_dc_only_with_exact_integration(self):
        q = 2.0 * np.diff(IRREGULAR)[:, None]
        np.testing.assert_allclose(coefficients(displacements(q, IRREGULAR))[:, 0], [2, 0, 0], atol=1e-12)
        self.assertGreater(abs(coefficients(displacements(q, IRREGULAR), integration="midpoint")[2, 0]), 0.5)

    def test_known_harmonic_converges_on_uniform_and_irregular_grids(self):
        # rate = cos(4 pi t) on [0, 1], so C_2 = 1/2 and C_0 = C_1 = 0.
        rng = np.random.default_rng(1)
        for times in (np.linspace(0, 1, 501), np.r_[0, np.sort(rng.uniform(size=2000)), 1]):
            q = np.diff(np.sin(4 * np.pi * times))[:, None] / (4 * np.pi)
            np.testing.assert_allclose(coefficients(displacements(q, times))[:, 0], [0, 0, 0.5], atol=1e-3)

    def test_uniform_exact_is_midpoint_scaled_by_sinc(self):
        intervals = displacements(np.random.default_rng(2).normal(size=(5, 3)), np.arange(6.0) * 3)
        np.testing.assert_allclose(
            coefficients(intervals),
            coefficients(intervals, integration="midpoint") * np.sinc(np.arange(3) / 5)[:, None], atol=1e-14)

    def test_midpoint_reproduces_the_frame_api(self):
        features = np.random.default_rng(3).normal(size=(6, 4)).astype(np.float32)
        frame = spectral_descriptor(features, IRREGULAR, SpectralConfig(frequency_mode="sampling_aware"))
        intervals = displacements(np.diff(features.astype(np.float64), axis=0), IRREGULAR)
        result = interval_spectral_descriptor(intervals, IntervalSpectralConfig(integration="midpoint"))
        np.testing.assert_allclose(result.descriptor, frame, rtol=1e-6)


class IntervalContractTests(unittest.TestCase):
    def test_displacement_and_rate_agree_and_kind_is_required(self):
        q = np.random.default_rng(4).normal(size=(5, 3))
        rate = TemporalIntervals.from_positions(q / np.diff(IRREGULAR)[:, None], IRREGULAR, "rate")
        np.testing.assert_allclose(coefficients(rate), coefficients(displacements(q, IRREGULAR)), atol=1e-14)
        with self.assertRaisesRegex(ValueError, "explicitly"):
            TemporalIntervals.from_positions(q, IRREGULAR, None)

    def test_zero_duration_rows_are_dropped_counted_and_never_evaluated(self):
        clean = displacements([[1.0], [3.0]], [0, 1, 3])
        for kind, rows in (("displacement", [[1.0], [99.0], [3.0]]), ("rate", [[1.0], [np.inf], [1.5]])):
            repeated = TemporalIntervals.from_positions(rows, [0, 1, 1, 3], kind)
            self.assertEqual(repeated.dropped_interval_count, 1)
            np.testing.assert_allclose(coefficients(repeated), coefficients(clean), atol=1e-14)

    def test_dimension_is_fixed_and_unresolved_harmonics_are_flagged(self):
        for representation, size in (("magnitude", 6), ("real_imag", 12)):
            config = IntervalSpectralConfig(coefficient_representation=representation)
            for count in (1, 2, 5, 40):
                result = interval_spectral_descriptor(displacements(np.ones((count, 2)), np.arange(count + 1)), config)
                self.assertEqual((result.descriptor.shape, result.descriptor.dtype), ((size,), np.float32))
                self.assertEqual(int(result.resolved.sum()), min(3, count // 2 + 1))

    def test_uniform_mode_rejects_irregular_and_matches_on_uniform(self):
        q = np.random.default_rng(5).normal(size=(5, 2))
        with self.assertRaisesRegex(ValueError, "equal interval durations"):
            coefficients(displacements(q, IRREGULAR), sampling="uniform")
        for times in (np.arange(6.0), 1.7e9 + np.arange(6) * 0.04):
            intervals = displacements(q, times)
            np.testing.assert_allclose(coefficients(intervals, sampling="uniform"), coefficients(intervals), rtol=1e-4)

    def test_no_valid_interval_is_strict_unless_opted_in(self):
        empty = displacements(np.ones((5, 2)), np.full(6, 7.0))
        strict = IntervalSpectralConfig()
        for function in (interval_spectral_descriptor, matched_time_domain_descriptor):
            with self.assertRaises(NoValidIntervalError):
                function(empty, strict)
        optional = IntervalSpectralConfig(no_valid_interval="zero", normalization="l2")
        result = interval_spectral_descriptor(empty, optional)
        self.assertFalse(result.valid)
        self.assertEqual(result.dropped_interval_count, 5)
        np.testing.assert_array_equal(result.descriptor, np.zeros(6, dtype=np.float32))
        self.assertFalse(matched_time_domain_descriptor(empty, optional)[1])
        # A motionless tracklet is also zero, but is a real measurement.
        self.assertTrue(interval_spectral_descriptor(displacements(np.zeros((5, 2)), np.arange(6)), optional).valid)

    def test_l2_keeps_signs_and_leaves_raw_coefficients_unscaled(self):
        intervals = displacements([[-5.0], [-1.0], [-2.0], [-9.0], [-3.0]], np.arange(6))
        raw = interval_spectral_descriptor(intervals, IntervalSpectralConfig(coefficient_representation="real_imag"))
        unit = interval_spectral_descriptor(
            intervals, IntervalSpectralConfig(coefficient_representation="real_imag", normalization="l2"))
        np.testing.assert_allclose(unit.descriptor, raw.descriptor / np.linalg.norm(raw.descriptor), rtol=1e-6)
        self.assertLess(unit.descriptor[0], 0)
        np.testing.assert_array_equal(unit.coefficients, raw.coefficients)

    def test_invalid_structures_and_configs_are_rejected(self):
        for call in (
            lambda: displacements(np.ones((2, 1)), [0, 2, 1]),
            lambda: displacements(np.ones((2, 1)), [0, 1]),
            lambda: displacements([[np.nan]], [0, 1]),
            lambda: TemporalIntervals(np.ones((1, 1)), "rate", [0.0]),
            lambda: IntervalSpectralConfig(num_frequencies=4),
            lambda: IntervalSpectralConfig(integration="trapezoid"),
        ):
            with self.assertRaises(ValueError):
                call()


class ControlTests(unittest.TestCase):
    def test_shuffle_keeps_dc_and_always_changes_magnitudes(self):
        intervals = displacements(np.random.default_rng(6).normal(size=(5, 3)), IRREGULAR)
        original = np.abs(coefficients(intervals))
        for seed in range(200):
            shuffled, effective = shuffle_intervals(intervals, np.random.default_rng(seed))
            changed = np.abs(coefficients(shuffled))
            self.assertTrue(effective)
            np.testing.assert_allclose(changed[0], original[0], atol=1e-12)
            self.assertGreater(np.abs(changed[1:] - original[1:]).max(), 1e-6)
        _, effective = shuffle_intervals(displacements(np.ones((3, 1)), np.arange(4)), np.random.default_rng(0))
        self.assertFalse(effective)

    def test_reversal_and_cyclic_shift_do_not_change_magnitudes(self):
        # Why shuffle_intervals never draws these orders.
        intervals = displacements(np.random.default_rng(7).normal(size=(5, 3)), IRREGULAR)
        for order in ([4, 3, 2, 1, 0], [2, 3, 4, 0, 1]):
            moved = TemporalIntervals(intervals.values[order], "displacement", intervals.durations[order])
            np.testing.assert_allclose(np.abs(coefficients(moved)), np.abs(coefficients(intervals)), atol=1e-12)

    def test_time_domain_control_matches_dimension_and_mean_rate(self):
        q = np.random.default_rng(8).normal(size=(5, 2))
        for representation in ("magnitude", "real_imag"):
            config = IntervalSpectralConfig(coefficient_representation=representation)
            intervals = displacements(q, IRREGULAR)
            control, valid = matched_time_domain_descriptor(intervals, config)
            self.assertTrue(valid)
            self.assertEqual(control.shape, interval_spectral_descriptor(intervals, config).descriptor.shape)
            np.testing.assert_allclose(control.reshape(-1, 2).mean(axis=0), q.sum(axis=0) / 9, atol=1e-6)


class GeometryAdapterTests(unittest.TestCase):
    def test_every_supported_control_recovers_durations_and_kind(self):
        found = set()
        for case in FIXTURE["cases"]:
            if case["descriptor"] == "reversed_temporal_order":
                continue
            with self.subTest(case=case["name"], descriptor=case["descriptor"]):
                intervals = intervals_from_geometry_v1(
                    case["vectors"], case["centers"], case["positions"], geometry_config(case["descriptor"]))
                steps = np.diff(case["positions"])
                np.testing.assert_array_equal(intervals.durations, steps[steps > 0])
                np.testing.assert_allclose(intervals.centers, case["centers"])
                found.add((case["descriptor"], intervals.value_kind))
        self.assertEqual(found, set(GEOMETRY_V1_VALUE_KINDS.items()))

    def test_rate_and_displacement_controls_compose_identically(self):
        by_key = {(case["name"], case["descriptor"]): case for case in FIXTURE["cases"]}
        for name in ("uniform", "duplicate", "irregular", "one_interval"):
            outputs = []
            for descriptor in ("geodesic_parallel_transport", "sampling_aware_geodesic_rate", "mean_rate"):
                case = by_key[name, descriptor]
                outputs.append(coefficients(intervals_from_geometry_v1(
                    case["vectors"], case["centers"], case["positions"], geometry_config(descriptor))))
            np.testing.assert_allclose(outputs[1], outputs[0], atol=1e-14)
            np.testing.assert_array_equal(outputs[1], outputs[2])

    def test_composition_matches_the_frame_api_without_a_second_transform(self):
        modes = {"origin_tangent_displacement": "origin_tangent", "geodesic_parallel_transport": "geodesic",
                 "euclidean_displacement": "euclidean"}
        for case in FIXTURE["cases"]:
            if case["descriptor"] not in modes:
                continue
            with self.subTest(case=case["name"], descriptor=case["descriptor"]):
                frame = spectral_descriptor(
                    np.asarray(case["features"], dtype=np.float32), case["positions"],
                    SpectralConfig(representation=modes[case["descriptor"]], frequency_mode="sampling_aware"))
                intervals = intervals_from_geometry_v1(
                    case["vectors"], case["centers"], case["positions"], geometry_config(case["descriptor"]))
                result = interval_spectral_descriptor(intervals, IntervalSpectralConfig(integration="midpoint"))
                np.testing.assert_allclose(result.descriptor, frame, atol=1e-6)

    def test_unrecoverable_metadata_fails_explicitly(self):
        case = next(c for c in FIXTURE["cases"] if c["name"] == "irregular")
        vectors, centers, positions = case["vectors"], case["centers"], case["positions"]
        good = "geodesic_parallel_transport"
        shifted = np.asarray(positions) + 0.5
        for message, arguments in (
            ("required to recover", (vectors, centers, None, geometry_config(good))),
            ("do not match", (vectors, centers, shifted, geometry_config(good))),
            ("valid intervals", (vectors, centers, [0, 3, 3, 8, 9, 15], geometry_config(good))),
            ("no longer match", (vectors, centers, positions, geometry_config("reversed_temporal_order"))),
            ("value kind", (vectors, centers, positions, geometry_config("future_control"))),
            ("geometry-v1", (vectors, centers, positions, geometry_config(good, descriptor_version="geometry-v2"))),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                intervals_from_geometry_v1(*arguments)

    def test_sample_order_positions_are_recoverable(self):
        config = geometry_config("euclidean_displacement", temporal_position_kind="sample_order")
        intervals = intervals_from_geometry_v1(np.ones((3, 2)), [0.5, 1.5, 2.5], None, config)
        np.testing.assert_array_equal(intervals.durations, np.ones(3))

    def test_empty_sequence_never_reaches_geometry(self):
        def forbidden(*_):
            raise AssertionError("geometry must not be called")

        intervals = geometry_v1_intervals(
            np.zeros((6, 4), dtype=np.float32), np.zeros(6), geometry_config("geodesic_parallel_transport"), forbidden)
        with self.assertRaises(NoValidIntervalError):
            interval_spectral_descriptor(intervals, IntervalSpectralConfig())

    def test_live_geometry_package(self):
        try:
            from geometry import GeometryConfig, transported_temporal_vectors
        except ImportError:
            self.skipTest("geometry package from research/geometry is not on this branch")
        for case in FIXTURE["cases"]:
            if case["descriptor"] == "reversed_temporal_order":
                continue
            config = GeometryConfig(case["representation"], temporal_position_kind="frame_indices",
                                    descriptor=case["descriptor"])
            intervals = geometry_v1_intervals(
                np.asarray(case["features"], dtype=np.float32), np.asarray(case["positions"], dtype=np.float64),
                config, transported_temporal_vectors)
            np.testing.assert_allclose(intervals.values, case["vectors"], atol=1e-12)


class AblationConfigTests(unittest.TestCase):
    def test_every_arm_is_constructible(self):
        plan = json.loads((ROOT / "configs/spectral_ablation.json").read_text(encoding="utf-8"))
        names = [arm["name"] for arm in plan["arms"]]
        self.assertEqual(len(names), len(set(names)))
        for arm in plan["arms"]:
            if arm["kind"] != "baseline":
                IntervalSpectralConfig(**dict(plan["spectral_defaults"], **arm.get("overrides", {})))
                self.assertIn(arm["geometry"], GEOMETRY_V1_VALUE_KINDS)


if __name__ == "__main__":
    unittest.main()
