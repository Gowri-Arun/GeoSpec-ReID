"""Regenerate geometry_v1_vectors.json from the real geometry-v1 package.

Run from the repository root with a checkout of research/geometry (d76fb31) on PYTHONPATH:
    PYTHONPATH=/path/to/geometry-checkout python tests/fixtures/generate_geometry_v1.py
All inputs are synthetic; they are not HHA features.
"""
import json
from pathlib import Path

import numpy as np

from geometry.config import GeometryConfig
from geometry.descriptor import transported_temporal_vectors
from geometry.poincare_numpy import expmap0

POSITIONS = {
    "uniform": [0, 2, 4, 6, 8, 10],
    "duplicate": [0, 1, 1, 4, 7, 11],
    "irregular": [0, 3, 4, 8, 9, 15],
    "one_interval": [3, 3, 3, 3, 3, 5],
}
CONTROLS = (
    ("poincare_ball", "origin_tangent_displacement"),
    ("poincare_ball", "geodesic_parallel_transport"),
    ("poincare_ball", "sampling_aware_geodesic_rate"),
    ("poincare_ball", "mean_rate"),
    ("poincare_ball", "reversed_temporal_order"),
    ("euclidean_cls", "euclidean_displacement"),
)


def main():
    rng = np.random.RandomState(17)
    cases = []
    for name, positions in POSITIONS.items():
        tangent = rng.normal(scale=0.3, size=(6, 4))
        for representation, descriptor in CONTROLS:
            features = (expmap0(tangent) if representation == "poincare_ball" else tangent).astype(np.float32)
            config = GeometryConfig(representation, temporal_position_kind="frame_indices", descriptor=descriptor)
            vectors, centers = transported_temporal_vectors(features, np.asarray(positions, dtype=np.float64), config)
            cases.append({"name": name, "positions": positions, "representation": representation,
                          "descriptor": descriptor, "features": features.tolist(),
                          "vectors": vectors.tolist(), "centers": centers.tolist()})
    payload = {"source": "research/geometry d76fb31, synthetic inputs", "descriptor_version": "geometry-v1",
               "cases": cases}
    path = Path(__file__).with_name("geometry_v1_vectors.json")
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
