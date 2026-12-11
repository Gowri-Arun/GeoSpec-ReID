"""Read-only adapter for ``hha_diagnostic_cache_v2`` extraction artifacts."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from .poincare_numpy import validate_ball

FORMAT_VERSION = "hha_diagnostic_cache_v2"


@dataclass(frozen=True)
class TrackletRecord:
    features: np.ndarray
    temporal_positions: np.ndarray
    temporal_position_kind: str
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
    hierarchical_memory: np.ndarray | None
    timestamp_provenance: str | None


def _read_json(path):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("invalid JSON file: {}".format(path)) from exc


def _timestamp_map(sidecar):
    if sidecar is None:
        return None, None
    payload = _read_json(Path(sidecar))
    if not isinstance(payload, dict) or not isinstance(payload.get("provenance"), str) or not payload["provenance"]:
        raise ValueError("timestamp sidecar requires a non-empty provenance string")
    values = payload.get("timestamps")
    if not isinstance(values, dict):
        raise ValueError("timestamp sidecar requires a timestamps object keyed by tracklet_id")
    return values, payload["provenance"]


def _manifest(cache_dir):
    manifest_path = cache_dir / "cache_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("cache_manifest.json is required")
    value = _read_json(manifest_path)
    required = ("format_version", "checkpoint_sha256", "dataset_split", "sequence_length", "chunks", "extraction")
    if not isinstance(value, dict) or any(key not in value for key in required) or value["format_version"] != FORMAT_VERSION:
        raise ValueError("invalid cache manifest")
    if not isinstance(value["checkpoint_sha256"], str) or not value["checkpoint_sha256"]:
        raise ValueError("manifest lacks checkpoint provenance")
    if not isinstance(value["sequence_length"], int) or value["sequence_length"] < 2:
        raise ValueError("manifest sequence_length must be >= 2")
    if not isinstance(value["chunks"], list) or not value["chunks"] or any(not isinstance(x, str) for x in value["chunks"]):
        raise ValueError("manifest chunks must be a non-empty list")
    actual = sorted(path.name for path in cache_dir.glob("*.npz"))
    if actual != sorted(value["chunks"]):
        raise ValueError("cache chunks differ from manifest")
    return value


def load_tracklets(cache_dir, feature_stream="hyperbolic_temporal", timestamp_sidecar=None):
    """Load one feature stream without writing or changing cache artifacts.

    ``frame_cls`` becomes ``euclidean_cls``. ``hyperbolic_temporal`` becomes
    ``poincare_ball`` at c=1; retrieval and memory remain metadata, never input
    features.  External sidecars must be JSON with ``provenance`` and timestamps.
    """
    if feature_stream not in ("frame_cls", "hyperbolic_temporal"):
        raise ValueError("feature_stream must be frame_cls or hyperbolic_temporal")
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        raise ValueError("cache directory does not exist")
    manifest = _manifest(cache_dir); timestamp_values, provenance = _timestamp_map(timestamp_sidecar)
    records, seen = [], set()
    for chunk_name in sorted(manifest["chunks"]):
        archive_path = cache_dir / chunk_name; metadata_path = archive_path.with_suffix(".json")
        if not metadata_path.is_file():
            raise ValueError("missing metadata for {}".format(chunk_name))
        metadata = _read_json(metadata_path)
        if not isinstance(metadata, list):
            raise ValueError("chunk metadata must be a list")
        try:
            with np.load(archive_path, allow_pickle=False) as arrays:
                required = ("frame_cls", "hyperbolic_temporal", "retrieval_embedding")
                if any(name not in arrays for name in required):
                    raise ValueError("missing required arrays in {}".format(chunk_name))
                frame, hyper, retrieval = (arrays[name] for name in required)
                memory = arrays["hierarchical_memory"] if "hierarchical_memory" in arrays else None
                if frame.dtype != np.float32 or hyper.dtype != np.float32 or retrieval.dtype != np.float32:
                    raise ValueError("v2 diagnostic arrays must be float32")
                if frame.ndim != 3 or hyper.shape != frame.shape or retrieval.ndim != 2 or retrieval.shape[0] != frame.shape[0]:
                    raise ValueError("inconsistent diagnostic array dimensions")
                if frame.shape[1] != manifest["sequence_length"] or frame.shape[0] != len(metadata):
                    raise ValueError("chunk metadata/array alignment failure")
                if memory is not None and (memory.dtype != np.float32 or memory.shape[0] != frame.shape[0]):
                    raise ValueError("invalid hierarchical_memory")
                if not (np.isfinite(frame).all() and np.isfinite(hyper).all() and np.isfinite(retrieval).all() and (memory is None or np.isfinite(memory).all())):
                    raise ValueError("non-finite diagnostic array")
                for index, meta in enumerate(metadata):
                    required_meta = ("pid", "modality", "camera", "tracklet_id", "sampled_frame_indices")
                    if not isinstance(meta, dict) or any(key not in meta for key in required_meta):
                        raise ValueError("incomplete metadata")
                    tracklet_id = meta["tracklet_id"]
                    if not isinstance(tracklet_id, str) or not tracklet_id or tracklet_id in seen:
                        raise ValueError("invalid or duplicate tracklet_id")
                    seen.add(tracklet_id)
                    indices = np.asarray(meta["sampled_frame_indices"], dtype=np.float64)
                    if indices.shape != (manifest["sequence_length"],) or not np.isfinite(indices).all() or np.any(indices < 0) or np.any(np.diff(indices) < 0):
                        raise ValueError("sampled_frame_indices must be finite, nonnegative and nondecreasing")
                    length = meta.get("tracklet_length")
                    if length is not None and (not isinstance(length, int) or length <= 0 or np.any(indices >= length)):
                        raise ValueError("sampled_frame_indices exceed tracklet_length")
                    if timestamp_values is None:
                        positions, kind, record_provenance = indices, "frame_indices", None
                    else:
                        if tracklet_id not in timestamp_values:
                            raise ValueError("timestamp sidecar lacks {}".format(tracklet_id))
                        positions = np.asarray(timestamp_values[tracklet_id], dtype=np.float64)
                        if positions.shape != indices.shape or not np.isfinite(positions).all() or np.any(np.diff(positions) < 0):
                            raise ValueError("invalid timestamps for {}".format(tracklet_id))
                        kind, record_provenance = "timestamps", provenance
                    features = np.array(frame[index] if feature_stream == "frame_cls" else hyper[index], copy=True)
                    representation = "euclidean_cls" if feature_stream == "frame_cls" else "poincare_ball"
                    curvature = None if feature_stream == "frame_cls" else 1.0
                    if curvature is not None:
                        validate_ball(features.astype(np.float64), curvature)
                    sources = meta.get("timestamps", meta.get("source_filenames", ()))
                    if not isinstance(sources, (list, tuple)):
                        raise ValueError("source filenames must be a sequence")
                    records.append(TrackletRecord(features=features, temporal_positions=np.array(positions, dtype=np.float64, copy=True), temporal_position_kind=kind, representation=representation, curvature=curvature, tracklet_id=tracklet_id, pid=int(meta["pid"]), camera=int(meta["camera"]), modality=int(meta["modality"]), dataset_split=manifest["dataset_split"], sampled_frame_indices=tuple(int(x) for x in indices), source_filenames=tuple(str(x) for x in sources), duplicate_interval_indices=tuple(int(x) for x in np.flatnonzero(np.diff(indices) == 0)), checkpoint_sha256=manifest["checkpoint_sha256"], cache_format_version=manifest["format_version"], retrieval_embedding=np.array(retrieval[index], copy=True), hierarchical_memory=None if memory is None else np.array(memory[index], copy=True), timestamp_provenance=record_provenance))
        except (OSError, ValueError) as exc:
            if isinstance(exc, ValueError):
                raise
            raise ValueError("unable to read {}".format(archive_path)) from exc
    if timestamp_values is not None and set(timestamp_values) != seen:
        raise ValueError("timestamp sidecar tracklet IDs do not match cache")
    return records
