"""Read-only geometry records backed by the canonical HHA feature cache."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from tools.feature_cache import FORMAT_VERSION, PROTOCOL_MIN_LENGTH, load_feature_cache

from .poincare_numpy import validate_ball


@dataclass(frozen=True)
class TrackletRecord:
    features: np.ndarray
    temporal_positions: np.ndarray
    temporal_position_kind: str
    temporal_unit: str
    representation: str
    curvature: float | None
    tracklet_id: str
    pid: int
    camera: int
    modality: int
    dataset_split: str
    sampled_frame_indices: tuple
    source_filenames: tuple
    duplicate_interval_indices: tuple
    checkpoint_sha256: str
    cache_format_version: str
    retrieval_embedding: np.ndarray
    timestamp_provenance: str


def _read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("invalid JSON file: {}".format(path)) from exc


def _timestamp_map(sidecar):
    if sidecar is None:
        return None, None, None
    payload = _read_json(sidecar)
    if not isinstance(payload, dict) or not isinstance(payload.get("provenance"), str) or not payload["provenance"]:
        raise ValueError("timestamp sidecar requires a non-empty provenance string")
    if not isinstance(payload.get("temporal_unit"), str) or not payload["temporal_unit"]:
        raise ValueError("timestamp sidecar requires a non-empty temporal_unit string")
    if not isinstance(payload.get("timestamps"), dict):
        raise ValueError("timestamp sidecar requires a timestamps object keyed by tracklet_id")
    return payload["timestamps"], payload["provenance"], payload["temporal_unit"]


def _manifest(cache_dir):
    manifest_path = Path(cache_dir) / "cache_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("cache_manifest.json is required")
    value = _read_json(manifest_path)
    if not isinstance(value, dict) or value.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported cache format")
    dataset_split, protocol = value.get("dataset_split"), value.get("protocol")
    if dataset_split not in ("train", "test") or protocol not in PROTOCOL_MIN_LENGTH:
        raise ValueError("cache has an unsupported split or protocol")
    if value.get("min_tracklet_length") != PROTOCOL_MIN_LENGTH[protocol]:
        raise ValueError("cache protocol and minimum tracklet length disagree")
    compatibility = value.get("compatibility")
    required = {"checkpoint_sha256", "feature_source_sha256", "vcm_info_sha256", "sequence_length",
                "image_size", "preprocessing", "frame_sampling"}
    if not isinstance(compatibility, dict) or set(compatibility) != required:
        raise ValueError("cache has an incompatible feature schema")
    if value.get("checkpoint_sha256") != compatibility["checkpoint_sha256"]:
        raise ValueError("cache checkpoint provenance disagrees with compatibility metadata")
    if not isinstance(compatibility["sequence_length"], int) or compatibility["sequence_length"] < 2:
        raise ValueError("cache has an invalid sequence length")
    if value.get("sequence_length") != compatibility["sequence_length"]:
        raise ValueError("cache sequence length disagrees with compatibility metadata")
    if compatibility["frame_sampling"] != "video_test_indices":
        raise ValueError("cache uses unsupported temporal sampling")
    return value


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("{} must be an integer".format(name))
    return int(value)


def load_tracklets(cache_dir, feature_stream="hyperbolic_temporal", timestamp_sidecar=None):
    """Load one canonical HHA cache stream without modifying cache artifacts.

    Default positions are sampled frame indices with the explicit ``frame_index``
    unit. Numeric timestamp sidecars must supply both provenance and a unit.
    """
    if feature_stream not in ("frame_cls", "hyperbolic_temporal"):
        raise ValueError("feature_stream must be frame_cls or hyperbolic_temporal")
    manifest = _manifest(cache_dir)
    cache = load_feature_cache(cache_dir, manifest["dataset_split"], manifest["min_tracklet_length"],
                               array_names=(feature_stream, "retrieval_embedding"))
    timestamp_values, timestamp_provenance, temporal_unit = _timestamp_map(timestamp_sidecar)
    sequence_length = manifest["sequence_length"]
    records, seen, modalities = [], set(), set()
    for features, retrieval, metadata in zip(cache.arrays[feature_stream], cache.arrays["retrieval_embedding"], cache.metadata):
        required = ("pid", "modality", "camera", "tracklet_id", "tracklet_length", "sampled_frame_indices", "timestamps")
        if not isinstance(metadata, dict) or any(key not in metadata for key in required):
            raise ValueError("cache metadata is incomplete")
        tracklet_id = metadata["tracklet_id"]
        if not isinstance(tracklet_id, str) or not tracklet_id or tracklet_id in seen:
            raise ValueError("cache has an invalid or duplicate tracklet ID")
        seen.add(tracklet_id)
        pid = _integer(metadata["pid"], "pid")
        camera = _integer(metadata["camera"], "camera")
        modality = _integer(metadata["modality"], "modality")
        if modality not in (0, 1):
            raise ValueError("cache modality must be RGB (0) or IR (1)")
        modalities.add(modality)
        length = _integer(metadata["tracklet_length"], "tracklet_length")
        indices = np.asarray(metadata["sampled_frame_indices"], dtype=np.float64)
        if (indices.shape != (sequence_length,) or not np.isfinite(indices).all() or np.any(indices < 0)
                or np.any(indices != np.floor(indices)) or np.any(np.diff(indices) < 0) or np.any(indices >= length)):
            raise ValueError("sampled_frame_indices must be nonnegative, integral and nondecreasing within tracklet_length")
        if features.ndim != 2 or features.shape[0] != sequence_length or features.shape[1] < 1:
            raise ValueError("feature stream has invalid temporal dimensions")
        if retrieval.ndim != 1 or retrieval.shape[0] < 1:
            raise ValueError("retrieval_embedding has invalid dimensions")
        sources = metadata["timestamps"]
        if not isinstance(sources, list) or len(sources) != sequence_length or any(not isinstance(value, str) for value in sources):
            raise ValueError("timestamps must be sampled source filenames")
        if timestamp_values is None:
            positions, kind, provenance, unit = indices, "frame_indices", "cached sampled_frame_indices", "frame_index"
        else:
            if tracklet_id not in timestamp_values:
                raise ValueError("timestamp sidecar lacks {}".format(tracklet_id))
            positions = np.asarray(timestamp_values[tracklet_id], dtype=np.float64)
            if positions.shape != indices.shape or not np.isfinite(positions).all() or np.any(np.diff(positions) < 0):
                raise ValueError("invalid timestamps for {}".format(tracklet_id))
            kind, provenance, unit = "timestamps", timestamp_provenance, temporal_unit
        representation = "euclidean_cls" if feature_stream == "frame_cls" else "poincare_ball"
        curvature = None if feature_stream == "frame_cls" else 1.0
        if curvature is not None:
            validate_ball(features.astype(np.float64), curvature)
        records.append(TrackletRecord(
            features=np.array(features, copy=True), temporal_positions=np.array(positions, dtype=np.float64, copy=True),
            temporal_position_kind=kind, temporal_unit=unit, representation=representation, curvature=curvature,
            tracklet_id=tracklet_id, pid=pid, camera=camera, modality=modality, dataset_split=manifest["dataset_split"],
            sampled_frame_indices=tuple(int(value) for value in indices), source_filenames=tuple(sources),
            duplicate_interval_indices=tuple(int(value) for value in np.flatnonzero(np.diff(indices) == 0)),
            checkpoint_sha256=manifest["checkpoint_sha256"], cache_format_version=manifest["format_version"],
            retrieval_embedding=np.array(retrieval, copy=True), timestamp_provenance=provenance))
    if modalities != {0, 1}:
        raise ValueError("cache must contain RGB (0) and IR (1) tracklets")
    if timestamp_values is not None and set(timestamp_values) != seen:
        raise ValueError("timestamp sidecar tracklet IDs do not match cache")
    return records
