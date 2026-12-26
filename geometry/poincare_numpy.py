"""Validated float64 NumPy Poincare-ball operations.

Equations mirror ``PoincareBall`` in HHA at c=1.  Inputs are never projected:
points must have norm strictly below 1/sqrt(c).  ``EPS`` only bounds divisions and
artanh arguments near that open boundary.
"""
import math
import numpy as np

EPS = 1e-15


def _curvature(c: float) -> float:
    if isinstance(c, bool) or not isinstance(c, (int, float, np.floating)) or not np.isfinite(c) or c <= 0:
        raise ValueError("curvature must be a finite positive scalar")
    return float(c)


def _array(value, name="value"):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim < 1 or not np.isfinite(value).all():
        raise ValueError("{} must be a finite array with a coordinate dimension".format(name))
    return value


def validate_ball(points, c=1.0) -> None:
    points = _array(points, "points"); c = _curvature(c)
    if np.any(np.linalg.norm(points, axis=-1) >= 1.0 / math.sqrt(c)):
        raise ValueError("points must lie strictly inside the Poincare ball")


def _artanh(value):
    return np.arctanh(np.clip(value, -1.0 + EPS, 1.0 - EPS))


def mobius_add(x, y, c=1.0):
    x, y, c = _array(x, "x"), _array(y, "y"), _curvature(c)
    x2 = np.sum(x * x, axis=-1, keepdims=True); y2 = np.sum(y * y, axis=-1, keepdims=True)
    xy = np.sum(x * y, axis=-1, keepdims=True)
    return ((1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y) / np.maximum(1 + 2 * c * xy + c * c * x2 * y2, EPS)


def conformal_factor(x, c=1.0):
    x, c = _array(x, "x"), _curvature(c); validate_ball(x, c)
    return 2.0 / np.maximum(1.0 - c * np.sum(x * x, axis=-1, keepdims=True), EPS)


def expmap0(u, c=1.0):
    u, c = _array(u, "u"), _curvature(c); norm = np.linalg.norm(u, axis=-1, keepdims=True)
    return np.tanh(math.sqrt(c) * norm) * u / np.maximum(math.sqrt(c) * norm, EPS)


def logmap0(x, c=1.0):
    x, c = _array(x, "x"), _curvature(c); validate_ball(x, c)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return _artanh(math.sqrt(c) * norm) * x / np.maximum(math.sqrt(c) * norm, EPS)


def logmap(x, y, c=1.0):
    x, y, c = _array(x, "x"), _array(y, "y"), _curvature(c); validate_ball(x, c); validate_ball(y, c)
    sub = mobius_add(-x, y, c); norm = np.linalg.norm(sub, axis=-1, keepdims=True)
    return 2.0 * _artanh(math.sqrt(c) * norm) * sub / np.maximum(math.sqrt(c) * conformal_factor(x, c) * norm, EPS)


def gyration(u, v, w, c=1.0):
    u, v, w, c = _array(u, "u"), _array(v, "v"), _array(w, "w"), _curvature(c)
    u2 = np.sum(u * u, axis=-1, keepdims=True); v2 = np.sum(v * v, axis=-1, keepdims=True)
    uv = np.sum(u * v, axis=-1, keepdims=True); uw = np.sum(u * w, axis=-1, keepdims=True); vw = np.sum(v * w, axis=-1, keepdims=True)
    a = -c * c * uw * v2 + c * vw + 2 * c * c * uv * vw; b = -c * c * vw * u2 - c * uw
    return w + 2 * (a * u + b * v) / np.maximum(1 + 2 * c * uv + c * c * u2 * v2, EPS)


def parallel_transport(x, y, u, c=1.0):
    x, y, u, c = _array(x, "x"), _array(y, "y"), _array(u, "u"), _curvature(c); validate_ball(x, c); validate_ball(y, c)
    return gyration(y, -x, u, c) * conformal_factor(x, c) / conformal_factor(y, c)


def inner(x, u, v=None, c=1.0):
    x, u, c = _array(x, "x"), _array(u, "u"), _curvature(c); v = u if v is None else _array(v, "v")
    return (conformal_factor(x, c) ** 2 * np.sum(u * v, axis=-1, keepdims=True)).squeeze(-1)


def norm(x, u, c=1.0):
    return np.sqrt(np.maximum(inner(x, u, c=c), 0.0))


def distance(x, y, c=1.0):
    x, y, c = _array(x, "x"), _array(y, "y"), _curvature(c); validate_ball(x, c); validate_ball(y, c)
    return 2.0 * _artanh(math.sqrt(c) * np.linalg.norm(mobius_add(-x, y, c), axis=-1)) / math.sqrt(c)
