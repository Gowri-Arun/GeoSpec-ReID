"""Provenance and strict loading for hha_diagnostic_cache_v2 feature caches.

The format name is unchanged, so geospec_benchmark and the geometry adapter still read these caches.
The extra manifest fields let the ablation runner refuse features that do not belong together.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np

FORMAT_VERSION = "hha_diagnostic_cache_v2"
# "official" is HHA's own loader rule. "extended" is not comparable with published HHA results.
PROTOCOL_MIN_LENGTH = {"official": 12, "extended": 1}
INFO_FILES = ("train_name.txt", "track_train_info.txt", "test_name.txt", "track_test_info.txt", "query_IDX.txt")
FEATURE_SOURCES = ("network/model.py", "network/clip/model.py", "model_hyperbolic_poincare/**/*.py",
                   "data_loader/sampling.py", "data_loader/vcm_dataloader.py", "data_loader/vcm_data_manager.py",
                   "data_loader/loader.py", "tools/feature_extraction.py")
REPOSITORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_sources(root, patterns):
    """Hash source text by relative path, ignoring CRLF/LF checkout differences."""
    paths = sorted({os.path.relpath(path, root).replace(os.sep, "/") for pattern in patterns
                    for path in glob.glob(os.path.join(root, pattern), recursive=True)})
    if not paths:
        raise ValueError("no source files found under {}".format(root))
    digest = hashlib.sha256()
    for path in paths:
        with open(os.path.join(root, path), "rb") as handle:
            content = handle.read().replace(b"\r\n", b"\n")
        digest.update("{}:{}\n".format(path, hashlib.sha256(content).hexdigest()).encode())
    return digest.hexdigest()


def feature_compatibility(checkpoint_sha256, vcm_root, sequence_length, img_h, img_w, transform):
    """Everything that must be equal before two caches may be used in one experiment."""
    return {
        "checkpoint_sha256": checkpoint_sha256,
        "feature_source_sha256": sha256_sources(REPOSITORY, FEATURE_SOURCES),
        "vcm_info_sha256": {name: sha256_file(os.path.join(vcm_root, "info", name)) for name in INFO_FILES},
        "sequence_length": int(sequence_length),
        "image_size": [int(img_h), int(img_w)],
        "preprocessing": str(transform),
        "frame_sampling": "video_test_indices",
    }


@dataclass(frozen=True)
class FeatureCache:
    manifest: dict
    metadata: list
    arrays: dict


def load_feature_cache(cache_dir, dataset_split, min_tracklet_length,
                       array_names=("frame_cls", "hyperbolic_temporal", "retrieval_embedding")):
    """Load a complete, unmodified cache of the requested split, or raise."""
    path = os.path.join(cache_dir, "cache_manifest.json")
    if not os.path.isfile(path):
        raise ValueError("cache_manifest.json is missing: extraction did not finish")
    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported cache format")
    if "compatibility" not in manifest or "file_sha256" not in manifest:
        raise ValueError("cache predates provenance metadata; re-extract it")
    for key, expected in (("dataset_split", dataset_split), ("min_tracklet_length", min_tracklet_length)):
        if manifest.get(key) != expected:
            raise ValueError("cache {} is {!r}, expected {!r}".format(key, manifest.get(key), expected))

    present = sorted(name for name in os.listdir(cache_dir)
                     if name.endswith((".npz", ".json")) and name != "cache_manifest.json")
    if present != sorted(manifest["file_sha256"]):
        raise ValueError("cache files differ from manifest; stale or mixed extraction run")
    for name, digest in manifest["file_sha256"].items():
        if sha256_file(os.path.join(cache_dir, name)) != digest:
            raise ValueError("cache file {} was modified after extraction".format(name))

    metadata, parts = [], {name: [] for name in array_names}
    for chunk in sorted(manifest["chunks"]):
        with open(os.path.join(cache_dir, os.path.splitext(chunk)[0] + ".json"), encoding="utf-8") as handle:
            rows = json.load(handle)
        with np.load(os.path.join(cache_dir, chunk), allow_pickle=False) as arrays:
            for name in array_names:
                values = arrays[name]
                if len(values) != len(rows) or values.dtype != np.float32 or not np.isfinite(values).all():
                    raise ValueError("{} in {} is misaligned, non-finite or not float32".format(name, chunk))
                parts[name].append(values)
        metadata.extend(rows)
    if not metadata or len(metadata) != manifest["tracklet_count"]:
        raise ValueError("cache tracklet count differs from manifest")
    if len({row["tracklet_id"] for row in metadata}) != len(metadata):
        raise ValueError("cache contains duplicate tracklet IDs")
    return FeatureCache(manifest, metadata, {name: np.concatenate(values) for name, values in parts.items()})


def require_compatible(first, second):
    """Raise and name every setting on which two caches differ."""
    left, right = first.manifest["compatibility"], second.manifest["compatibility"]
    different = sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))
    if different:
        raise ValueError("feature caches are incompatible: {}".format(", ".join(different)))
