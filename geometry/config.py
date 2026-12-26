"""Configuration for the proposed, standalone geometry descriptor contract."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GeometryConfig:
    """Explicit controls; this proposed contract is not part of baseline HHA."""

    representation: str
    curvature: float = 1.0
    temporal_position_kind: str | None = None
    duplicate_policy: str = "drop_zero_duration"
    descriptor: str = "geodesic_parallel_transport"
    output: str = "mean_std"
    descriptor_version: str = "geometry-v1"

    def validate(self) -> None:
        if self.representation not in ("poincare_ball", "euclidean_cls"):
            raise ValueError("representation must be 'poincare_ball' or 'euclidean_cls'")
        if isinstance(self.curvature, bool) or self.curvature != 1.0:
            raise ValueError("only curvature=1.0 is verified against the HHA implementation")
        if self.temporal_position_kind not in ("frame_indices", "timestamps", "sample_order"):
            raise ValueError("temporal_position_kind must be explicitly declared")
        if self.duplicate_policy != "drop_zero_duration":
            raise ValueError("only duplicate_policy='drop_zero_duration' is supported")
        allowed = {
            "origin_tangent_displacement", "geodesic_parallel_transport",
            "sampling_aware_geodesic_rate", "euclidean_displacement",
            "mean_rate", "reversed_temporal_order",
        }
        if self.descriptor not in allowed:
            raise ValueError("unsupported descriptor control")
        if self.output != "mean_std":
            raise ValueError("only output='mean_std' is supported")
        if self.descriptor_version != "geometry-v1":
            raise ValueError("unsupported descriptor version")
        if self.representation == "poincare_ball" and self.descriptor == "euclidean_displacement":
            raise ValueError("euclidean_displacement requires representation='euclidean_cls'")
        if self.representation == "euclidean_cls" and self.descriptor != "euclidean_displacement":
            raise ValueError("Euclidean CLS supports only euclidean_displacement")
