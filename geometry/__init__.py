"""Standalone proposed geometry interface for GeoSpec-ReID research."""

from .config import GeometryConfig
from .descriptor import geometry_descriptor, transported_temporal_vectors

__all__ = ("GeometryConfig", "geometry_descriptor", "transported_temporal_vectors")
