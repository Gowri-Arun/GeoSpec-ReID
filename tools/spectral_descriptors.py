"""Fixed-size temporal Fourier descriptors for Euclidean and Poincare features."""

import math
from dataclasses import asdict, dataclass
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class SpectralConfig:
    """Serializable choices that define a spectral descriptor."""

    representation: str = "euclidean"
    frequency_mode: str = "uniform"
    num_frequencies: int = 3
    reference_sequence_length: int = 6
    fourier_estimator: str = "duration_weighted"
    coefficient_representation: str = "magnitude"
    curvature: float = 1.0
    normalization: str = "none"

    def __post_init__(self):
        if self.representation not in ("euclidean", "origin_tangent", "geodesic"):
            raise ValueError(
                "representation must be euclidean, origin_tangent, or geodesic"
            )
        if self.frequency_mode not in ("uniform", "sampling_aware"):
            raise ValueError("frequency_mode must be uniform or sampling_aware")
        if isinstance(self.num_frequencies, bool) or not isinstance(
            self.num_frequencies, int
        ):
            raise TypeError("num_frequencies must be an integer")
        if self.num_frequencies < 1:
            raise ValueError("num_frequencies must be positive")
        if isinstance(self.reference_sequence_length, bool) or not isinstance(
            self.reference_sequence_length, int
        ):
            raise TypeError("reference_sequence_length must be an integer")
        if self.reference_sequence_length < 2:
            raise ValueError("reference_sequence_length must be at least two")
        max_frequencies = (self.reference_sequence_length - 1) // 2 + 1
        if self.num_frequencies > max_frequencies:
            raise ValueError(
                "num_frequencies exceeds the independent uniform-grid bins "
                "for reference_sequence_length"
            )
        if self.fourier_estimator not in ("duration_weighted", "equal_interval"):
            raise ValueError(
                "fourier_estimator must be duration_weighted or equal_interval"
            )
        if self.coefficient_representation not in ("magnitude", "real_imag"):
            raise ValueError(
                "coefficient_representation must be magnitude or real_imag"
            )
        if isinstance(self.curvature, bool) or not isinstance(self.curvature, Real):
            raise TypeError("curvature must be a real number")
        if not math.isfinite(float(self.curvature)) or self.curvature <= 0:
            raise ValueError("curvature must be finite and positive")
        if self.normalization not in ("none", "l2"):
            raise ValueError("normalization must be none or l2")
        object.__setattr__(self, "curvature", float(self.curvature))

    @classmethod
    def hha_compatible(cls, **overrides):
        """Return the six-frame HHA preset with its fixed curvature."""
        if "curvature" in overrides and overrides["curvature"] != 1.0:
            raise ValueError("the HHA-compatible preset requires curvature 1.0")
        if (
            "reference_sequence_length" in overrides
            and overrides["reference_sequence_length"] != 6
        ):
            raise ValueError(
                "the HHA-compatible preset requires reference_sequence_length 6"
            )
        overrides["curvature"] = 1.0
        overrides.setdefault("reference_sequence_length", 6)
        overrides.setdefault("num_frequencies", 3)
        return cls(**overrides)

    def to_dict(self):
        """Return JSON-serializable configuration values."""
        return asdict(self)


def _validate_features(features):
    if not isinstance(features, np.ndarray):
        raise TypeError("features must be a numpy float32 array")
    if features.ndim != 2 or features.shape[0] < 1 or features.shape[1] < 1:
        raise ValueError("features must have shape [T, D] with T and D positive")
    if features.dtype != np.float32:
        raise TypeError("features must have dtype float32")
    if not np.isfinite(features).all():
        raise ValueError("features must contain only finite values")
    return features.astype(np.float64)


def _validate_timestamps(timestamps, length):
    if timestamps is None:
        return np.arange(length, dtype=np.float64)
    try:
        values = np.asarray(timestamps)
    except (TypeError, ValueError) as error:
        raise TypeError("timestamps must be a numeric array") from error
    if values.ndim != 1 or values.shape[0] != length:
        raise ValueError("timestamps must have shape [T] matching features")
    if values.dtype.kind not in "fiu":
        raise TypeError("timestamps must contain real numeric values")
    values = values.astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("timestamps must contain only finite values")
    if np.any(values[1:] < values[:-1]):
        raise ValueError("timestamps must be chronological and nondecreasing")
    return values


def _hyperbolic_intervals(features, config):
    norms = np.linalg.norm(features, axis=1)
    radius = 1.0 / math.sqrt(config.curvature)
    if not np.isfinite(norms).all() or np.any(norms >= radius):
        raise ValueError(
            "hyperbolic features must lie strictly inside the configured Poincare ball"
        )

    import torch

    from model_hyperbolic_poincare.manifolds.poincare import PoincareBall

    points = torch.from_numpy(features)
    curvature = torch.tensor(config.curvature, dtype=torch.float64)
    manifold = PoincareBall()
    if config.representation == "origin_tangent":
        with torch.no_grad():
            return manifold.logmap0(points, curvature).numpy()

    if len(features) == 1:
        return np.empty((0, features.shape[1]), dtype=np.float64)
    with torch.no_grad():
        tangent_displacements = manifold.logmap(points[:-1], points[1:], curvature)
        transported = manifold.ptransp(
            points[:-1], torch.zeros_like(points[:-1]), tangent_displacements, curvature
        )
    return transported.numpy()


def _normalized_interval_positions(timestamps, mode, positive_duration):
    interval_count = len(positive_duration)
    if interval_count == 0:
        return np.empty(0, dtype=np.float64)
    if mode == "uniform":
        positions = np.zeros(interval_count, dtype=np.float64)
        valid_count = int(np.count_nonzero(positive_duration))
        positions[positive_duration] = (
            np.arange(valid_count, dtype=np.float64) + 0.5
        ) / valid_count
        return positions

    span = timestamps[-1] - timestamps[0]
    if not math.isfinite(float(span)):
        raise ValueError("timestamp span must be finite")
    starts = (timestamps[:-1] - timestamps[0]) / span
    ends = (timestamps[1:] - timestamps[0]) / span
    return (starts + ends) / 2.0


def spectral_descriptor(features, timestamps, config):
    """Build a fixed-size Fourier descriptor from chronological features.

    Zero-duration intervals have zero measure. A sequence must contain at least
    one positive-duration interval. Frequencies unavailable at this sequence
    length are zero-filled, without padding the temporal signal.
    """
    if not isinstance(config, SpectralConfig):
        raise TypeError("config must be a SpectralConfig")
    values = _validate_features(features)
    positions = _validate_timestamps(timestamps, len(values))
    with np.errstate(over="ignore", invalid="ignore"):
        durations = np.diff(positions)
    if not np.isfinite(durations).all():
        raise ValueError("timestamp intervals must be finite")
    positive_duration = durations > 0
    if not positive_duration.any():
        raise ValueError("sequence must contain a positive-duration interval")
    total_duration = float(positions[-1] - positions[0])
    if not math.isfinite(total_duration) or total_duration <= 0:
        raise ValueError("sequence must have a finite positive timestamp span")

    if config.representation == "euclidean":
        interval_values = np.diff(values, axis=0)
    elif config.representation == "origin_tangent":
        tangent_points = _hyperbolic_intervals(values, config)
        interval_values = np.diff(tangent_points, axis=0)
    else:
        interval_values = _hyperbolic_intervals(values, config)

    valid_interval_count = int(np.count_nonzero(positive_duration))
    interval_positions = _normalized_interval_positions(
        positions, config.frequency_mode, positive_duration
    )
    available_frequencies = min(config.num_frequencies, valid_interval_count // 2 + 1)
    frequency_indices = np.arange(available_frequencies, dtype=np.float64)
    phases = np.exp(-2j * np.pi * np.outer(frequency_indices, interval_positions))
    coefficients = np.zeros(
        (config.num_frequencies, values.shape[1]), dtype=np.complex128
    )

    if config.fourier_estimator == "duration_weighted":
        weighted_intervals = np.zeros_like(interval_values, dtype=np.float64)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            np.divide(
                interval_values,
                total_duration,
                out=weighted_intervals,
                where=positive_duration[:, None],
            )
        if not np.isfinite(weighted_intervals).all():
            raise FloatingPointError("duration-weighted intervals are not finite")
        coefficients[:available_frequencies] = phases @ weighted_intervals
    else:
        rates = np.zeros_like(interval_values, dtype=np.float64)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            np.divide(
                interval_values,
                durations[:, None],
                out=rates,
                where=positive_duration[:, None],
            )
        if not np.isfinite(rates).all():
            raise FloatingPointError("temporal rates are not finite")
        coefficients[:available_frequencies] = (
            phases @ rates.astype(np.complex128)
        ) / valid_interval_count

    if config.coefficient_representation == "magnitude":
        descriptor = np.abs(coefficients).reshape(-1)
    else:
        descriptor = np.stack((coefficients.real, coefficients.imag), axis=-1).reshape(
            -1
        )
    if not np.isfinite(descriptor).all():
        raise FloatingPointError("Fourier coefficients are not finite")

    if config.normalization == "l2":
        scale = float(np.max(np.abs(descriptor))) if descriptor.size else 0.0
        if scale > 0:
            scaled = descriptor / scale
            descriptor = scaled / np.linalg.norm(scaled)

    with np.errstate(over="ignore", invalid="ignore"):
        result = descriptor.astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError(
            "descriptor cannot be represented as finite float32 values"
        )
    return result


def spectral_descriptors_batch(features, timestamps, config):
    """Build descriptors for a dense ``[B, T, D]`` float32 batch."""
    if not isinstance(config, SpectralConfig):
        raise TypeError("config must be a SpectralConfig")
    if not isinstance(features, np.ndarray):
        raise TypeError("features must be a numpy float32 array")
    if features.ndim != 3 or any(size < 1 for size in features.shape):
        raise ValueError(
            "batched features must have shape [B, T, D] with positive dimensions"
        )
    if features.dtype != np.float32:
        raise TypeError("features must have dtype float32")

    batch_size, sequence_length, _ = features.shape
    if timestamps is None:
        timestamp_rows = [None] * batch_size
    else:
        try:
            timestamp_values = np.asarray(timestamps)
        except (TypeError, ValueError) as error:
            raise TypeError("timestamps must be a numeric array") from error
        if timestamp_values.ndim == 1 and timestamp_values.shape[0] == sequence_length:
            timestamp_rows = [timestamp_values] * batch_size
        elif timestamp_values.ndim == 2 and timestamp_values.shape == (
            batch_size,
            sequence_length,
        ):
            timestamp_rows = list(timestamp_values)
        else:
            raise ValueError("timestamps must have shape [T] or [B, T]")

    return np.stack(
        [
            spectral_descriptor(features[index], timestamp_rows[index], config)
            for index in range(batch_size)
        ]
    )
