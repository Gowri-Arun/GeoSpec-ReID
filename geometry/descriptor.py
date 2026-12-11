"""Non-spectral temporal geometry descriptors proposed for research integration."""
import numpy as np

from .config import GeometryConfig
from .poincare_numpy import logmap, logmap0, parallel_transport, validate_ball


def _validate_inputs(features, timestamps, config):
    config.validate()
    if not isinstance(features, np.ndarray) or features.dtype != np.float32 or features.ndim != 2:
        raise ValueError("features must be a float32 array shaped [T, D]")
    if features.shape[0] < 2 or features.shape[1] < 1 or not np.isfinite(features).all():
        raise ValueError("features require finite T >= 2 and D >= 1")
    if timestamps is None:
        if config.temporal_position_kind != "sample_order":
            raise ValueError("positions are required unless sample_order is explicitly configured")
        positions = np.arange(features.shape[0], dtype=np.float64)
    else:
        if not isinstance(timestamps, np.ndarray) or timestamps.dtype != np.float64 or timestamps.shape != (features.shape[0],):
            raise ValueError("timestamps must be a float64 array shaped [T]")
        if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
            raise ValueError("timestamps must be finite and nondecreasing")
        positions = timestamps
    return features.astype(np.float64), positions


def transported_temporal_vectors(features: np.ndarray, timestamps: np.ndarray | None, config: GeometryConfig):
    """Return valid [N,D] temporal vectors and their [N] midpoint positions.

    Zero-duration intervals are removed.  At least one remaining interval is required.
    """
    values, positions = _validate_inputs(features, timestamps, config)
    duration = np.diff(positions); keep = duration > 0
    if not np.any(keep):
        raise ValueError("sequence has no positive-duration intervals")
    if config.representation == "poincare_ball":
        validate_ball(values, config.curvature)
        if config.descriptor == "origin_tangent_displacement":
            vectors = np.diff(logmap0(values, config.curvature), axis=0)
        else:
            vectors = parallel_transport(values[:-1], np.zeros_like(values[:-1]), logmap(values[:-1], values[1:], config.curvature), config.curvature)
    else:
        vectors = np.diff(values, axis=0)
    vectors = vectors[keep]; centers = ((positions[:-1] + positions[1:]) / 2.0)[keep]
    if config.descriptor in ("sampling_aware_geodesic_rate", "mean_rate"):
        vectors = vectors / duration[keep, None]
    if config.descriptor == "reversed_temporal_order":
        vectors = vectors[::-1]
    return vectors, centers


def geometry_descriptor(features: np.ndarray, timestamps: np.ndarray | None, config: GeometryConfig) -> np.ndarray:
    """Return the fixed ``2*D`` float32 vector [per-coordinate mean, std]."""
    vectors, _ = transported_temporal_vectors(features, timestamps, config)
    if config.descriptor == "mean_rate":
        aggregate = np.concatenate((vectors.mean(axis=0), np.zeros(vectors.shape[1])))
    else:
        aggregate = np.concatenate((vectors.mean(axis=0), vectors.std(axis=0)))
    if not np.isfinite(aggregate).all():
        raise ValueError("descriptor is non-finite")
    return aggregate.astype(np.float32)
