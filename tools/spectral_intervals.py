"""Fourier descriptors for interval signals that are already in one vector space.

This module never applies a hyperbolic map: transported geometry vectors are consumed as given.
The signal is modelled as a rate that is constant on each interval, so its normalized Fourier
coefficient over the total span S has the closed form (np.sinc(x) = sin(pi x) / (pi x))

    C_k = (1/S) sum_i q_i sinc(k dt_i / S) exp(-2 pi i k (m_i - t_0) / S),   q_i = rate_i * dt_i.

Zero-duration intervals have zero measure. They are dropped, and counted, before any coefficient
is evaluated. See docs/spectral_notes.md for the derivation and the adapter contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

DISPLACEMENT = "displacement"
RATE = "rate"

# geometry-v1 (research/geometry d76fb31) does not return the value kind, but its config fixes it.
GEOMETRY_V1_VALUE_KINDS = {
    "origin_tangent_displacement": DISPLACEMENT,
    "geodesic_parallel_transport": DISPLACEMENT,
    "euclidean_displacement": DISPLACEMENT,
    "sampling_aware_geodesic_rate": RATE,
    "mean_rate": RATE,
}


class NoValidIntervalError(ValueError):
    """The sequence has no positive-duration interval, so no rate signal exists."""


def _positions(positions):
    values = np.asarray(positions)
    if values.dtype.kind not in "fiu":
        raise TypeError("positions must contain real numeric values")
    values = values.astype(np.float64)
    if values.ndim != 1 or len(values) < 1 or not np.isfinite(values).all():
        raise ValueError("positions must be a finite array shaped [T] with T >= 1")
    with np.errstate(over="ignore"):
        durations = np.diff(values)
        span = values[-1] - values[0]
    if np.any(durations < 0):
        raise ValueError("positions must be chronological and nondecreasing")
    if not np.isfinite(span):
        raise ValueError("position span must be finite")
    return values, durations


@dataclass(frozen=True)
class TemporalIntervals:
    """Contiguous positive-duration intervals with an explicitly declared value kind.

    ``values`` is ``[N, D]``. ``N == 0`` is a legal description of a sequence without a valid
    interval; whether it may be turned into a descriptor is decided by IntervalSpectralConfig.
    """

    values: np.ndarray
    value_kind: str
    durations: np.ndarray
    start: float = 0.0
    dropped_interval_count: int = 0

    def __post_init__(self):
        if self.value_kind not in (DISPLACEMENT, RATE):
            raise ValueError("value_kind must be explicitly displacement or rate")
        for name, ndim in (("values", 2), ("durations", 1)):
            array = np.asarray(getattr(self, name))
            if array.dtype.kind not in "fiu":
                raise TypeError("{} must contain real numeric values".format(name))
            array = np.array(array, dtype=np.float64)
            if array.ndim != ndim or not np.isfinite(array).all():
                raise ValueError("{} must be finite with {} dimension(s)".format(name, ndim))
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if self.values.shape[1] < 1 or len(self.values) != len(self.durations):
            raise ValueError("values must have shape [N, D] with one duration per row and D >= 1")
        if np.any(self.durations <= 0):
            raise ValueError("durations must be positive; use from_positions to drop repeated positions")
        if not np.isfinite(self.start) or not np.isfinite(self.span):
            raise ValueError("start and total span must be finite")

    @classmethod
    def from_positions(cls, values, positions, value_kind):
        """Build from one row per adjacent position pair, dropping zero-duration rows.

        A dropped row is ignored whatever it holds: a rate is undefined there.
        """
        times, durations = _positions(positions)
        values = np.asarray(values)
        if values.ndim != 2 or len(values) != len(durations):
            raise ValueError("values must have one row per adjacent position pair")
        keep = durations > 0
        return cls(values[keep], value_kind, durations[keep], float(times[0]), int(np.sum(~keep)))

    @property
    def span(self):
        return float(np.sum(self.durations))

    @property
    def centers(self):
        ends = np.cumsum(self.durations)
        return self.start + ends - self.durations / 2.0

    @property
    def is_uniform(self):
        """Whether durations agree to within relative 1e-6 plus the rounding of their positions."""
        if not len(self.durations):
            return False
        magnitude = abs(self.start) + self.span
        tolerance = 1e-6 * self.durations.min() + 4 * np.finfo(np.float64).eps * magnitude
        return bool(np.ptp(self.durations) <= tolerance)


def intervals_from_geometry_v1(vectors, centers, positions, geometry_config):
    """Adapt ``transported_temporal_vectors`` output, recovering its missing metadata.

    geometry-v1 returns neither durations nor value kind. Centers alone cannot determine
    durations, so the *same positions given to geometry* are required and are verified against
    the returned centers. The value kind follows from ``geometry_config.descriptor``. Anything
    that cannot be recovered this way raises instead of being guessed.
    """
    if getattr(geometry_config, "descriptor_version", None) != "geometry-v1":
        raise ValueError("only the geometry-v1 contract is supported")
    if getattr(geometry_config, "duplicate_policy", None) != "drop_zero_duration":
        raise ValueError("only duplicate_policy='drop_zero_duration' is supported")
    descriptor = getattr(geometry_config, "descriptor", None)
    if descriptor == "reversed_temporal_order":
        raise ValueError(
            "reversed_temporal_order rows no longer match their centers; use shuffle_intervals instead"
        )
    if descriptor not in GEOMETRY_V1_VALUE_KINDS:
        raise ValueError("cannot determine the value kind of geometry descriptor {!r}".format(descriptor))

    vectors, centers = np.asarray(vectors), np.asarray(centers)
    if vectors.ndim != 2 or centers.shape != (len(vectors),):
        raise ValueError("geometry must supply vectors [N, D] and centers [N]")
    if positions is None:
        if getattr(geometry_config, "temporal_position_kind", None) != "sample_order":
            raise ValueError("the positions passed to geometry are required to recover durations")
        positions = np.arange(len(vectors) + 1, dtype=np.float64)
    times, durations = _positions(positions)
    keep = durations > 0
    expected = ((times[:-1] + times[1:]) / 2.0)[keep]
    if len(expected) != len(vectors):
        raise ValueError("positions imply {} valid intervals but geometry returned {}".format(
            len(expected), len(vectors)))
    if len(expected):
        tolerance = 1e-6 * durations[keep].min() + 4 * np.finfo(np.float64).eps * np.abs(times).max()
        # Written so that a non-finite center also fails.
        if not np.all(np.abs(centers - expected) <= tolerance):
            raise ValueError("geometry centers do not match the supplied positions")
    return TemporalIntervals(vectors, GEOMETRY_V1_VALUE_KINDS[descriptor], durations[keep],
                             float(times[0]), int(np.sum(~keep)))


def geometry_v1_intervals(features, positions, geometry_config, transported_temporal_vectors):
    """Call geometry's own function once and adapt the result.

    The function is passed in, so this module does not depend on the geometry package. geometry-v1
    raises when no interval is valid; that case is returned as an empty TemporalIntervals, which
    stays an error downstream unless the zero fallback is explicitly enabled.
    """
    if positions is not None:
        _, durations = _positions(positions)
        if not np.any(durations > 0):
            features = np.asarray(features)
            if features.ndim != 2 or len(features) != len(durations) + 1 or not np.isfinite(features).all():
                raise ValueError("features must be finite with shape [T, D] matching positions")
            empty = np.empty((0, features.shape[1]))
            return intervals_from_geometry_v1(empty, np.empty(0), positions, geometry_config)
    vectors, centers = transported_temporal_vectors(features, positions, geometry_config)
    return intervals_from_geometry_v1(vectors, centers, positions, geometry_config)


@dataclass(frozen=True)
class IntervalSpectralConfig:
    """Serializable choices for the interval API; SpectralConfig still governs the frame API."""

    num_frequencies: int = 3
    reference_interval_count: int = 5
    integration: str = "exact"
    sampling: str = "irregular"
    coefficient_representation: str = "magnitude"
    normalization: str = "none"
    no_valid_interval: str = "error"

    def __post_init__(self):
        for name in ("num_frequencies", "reference_interval_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError("{} must be an integer".format(name))
            if value < 1:
                raise ValueError("{} must be positive".format(name))
        if self.num_frequencies > self.reference_interval_count // 2 + 1:
            raise ValueError("num_frequencies exceeds the independent bins for reference_interval_count")
        for name, allowed in (
            ("integration", ("exact", "midpoint")),
            ("sampling", ("uniform", "irregular")),
            ("coefficient_representation", ("magnitude", "real_imag")),
            ("normalization", ("none", "l2")),
            ("no_valid_interval", ("error", "zero")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError("{} must be one of {}".format(name, ", ".join(allowed)))

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class IntervalSpectralResult:
    """Fixed-size float32 descriptor plus unnormalized diagnostics.

    ``valid`` is False only for the opt-in no-interval fallback. A constant sequence also has a
    zero descriptor, but it is a real measurement and stays valid.
    """

    descriptor: np.ndarray
    valid: bool
    coefficients: np.ndarray
    resolved: np.ndarray
    interval_count: int
    dropped_interval_count: int


def _finish(flat, normalization):
    if not np.isfinite(flat).all():
        raise FloatingPointError("descriptor values are not finite")
    scale = float(np.max(np.abs(flat)))
    if normalization == "l2" and scale > 0:
        flat = flat / scale
        flat = flat / np.linalg.norm(flat)
    with np.errstate(over="ignore"):
        result = flat.astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("descriptor cannot be represented as finite float32 values")
    return result


def _weighted_displacements(intervals):
    """Return q_i / S for either value kind."""
    with np.errstate(over="ignore", invalid="ignore"):
        if intervals.value_kind == RATE:
            weighted = intervals.values * (intervals.durations / intervals.span)[:, None]
        else:
            weighted = intervals.values / intervals.span
    if not np.isfinite(weighted).all():
        raise FloatingPointError("duration-weighted intervals are not finite")
    return weighted


def _check_inputs(intervals, config):
    if not isinstance(intervals, TemporalIntervals):
        raise TypeError("intervals must be a TemporalIntervals")
    if not isinstance(config, IntervalSpectralConfig):
        raise TypeError("config must be an IntervalSpectralConfig")
    if not len(intervals.values) and config.no_valid_interval == "error":
        raise NoValidIntervalError("sequence must contain a positive-duration interval")


def interval_spectral_descriptor(intervals, config):
    """Return an IntervalSpectralResult whose size depends only on ``config`` and D."""
    _check_inputs(intervals, config)
    count, dimension = intervals.values.shape
    coefficients = np.zeros((config.num_frequencies, dimension), dtype=np.complex128)
    resolved = np.zeros(config.num_frequencies, dtype=bool)
    if count:
        if config.sampling == "uniform":
            if not intervals.is_uniform:
                raise ValueError("sampling='uniform' requires equal interval durations")
            centers = (np.arange(count) + 0.5) / count
            widths = np.full(count, 1.0 / count)
        else:
            widths = intervals.durations / intervals.span
            centers = np.cumsum(widths) - widths / 2.0
        available = min(config.num_frequencies, count // 2 + 1)
        resolved[:available] = True
        harmonics = np.arange(available, dtype=np.float64)
        kernel = np.exp(-2j * np.pi * np.outer(harmonics, centers))
        if config.integration == "exact":
            kernel = kernel * np.sinc(np.outer(harmonics, widths))
        coefficients[:available] = kernel @ _weighted_displacements(intervals)
    if config.coefficient_representation == "magnitude":
        flat = np.abs(coefficients).reshape(-1)
    else:
        flat = np.stack((coefficients.real, coefficients.imag), axis=-1).reshape(-1)
    return IntervalSpectralResult(_finish(flat, config.normalization), bool(count), coefficients,
                                  resolved, count, intervals.dropped_interval_count)


def matched_time_domain_descriptor(intervals, config):
    """Non-spectral control with the same inputs, model, dimension and normalization.

    The piecewise-constant rate is integrated exactly over equal bins of normalized time: one bin
    per harmonic for magnitude, two for real_imag. Returns ``(descriptor, valid)``.
    """
    _check_inputs(intervals, config)
    count, dimension = intervals.values.shape
    bins = config.num_frequencies * (2 if config.coefficient_representation == "real_imag" else 1)
    if not count:
        return np.zeros(bins * dimension, dtype=np.float32), False
    widths = intervals.durations / intervals.span
    ends = np.cumsum(widths)
    starts = ends - widths
    edges = np.linspace(0.0, 1.0, bins + 1)
    overlap = np.minimum(ends, edges[1:, None]) - np.maximum(starts, edges[:-1, None])
    fraction = np.maximum(overlap, 0.0) / widths
    return _finish((bins * fraction @ _weighted_displacements(intervals)).reshape(-1), config.normalization), True


def shuffle_intervals(intervals, rng):
    """Time-shuffle control: permute whole (value, duration) intervals.

    Returns ``(intervals, effective)``. Values stay with their durations, so DC is unchanged.
    Cyclic shifts and reversals leave every coefficient magnitude unchanged, so those orders are
    never drawn. With three or fewer intervals no other order exists: the input is returned with
    ``effective=False`` and must not be counted as shuffled.
    """
    count = len(intervals.values)
    if count < 4:
        return intervals, False
    while True:
        order = rng.permutation(count)
        steps = np.diff(np.append(order, order[0])) % count
        if not (np.all(steps == 1) or np.all(steps == count - 1)):
            break
    return TemporalIntervals(intervals.values[order], intervals.value_kind, intervals.durations[order],
                             intervals.start, intervals.dropped_interval_count), True
