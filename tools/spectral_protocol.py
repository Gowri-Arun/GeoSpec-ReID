"""Retrieval protocol for spectral descriptors that are undefined on some tracklets.

Nothing is discarded silently. Every report holds the full set, where a pair touching an invalid
tracklet is scored by HHA alone, and the valid subset, where all methods see identical samples.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass

import numpy as np

DIRECTIONS = ("ir_to_rgb", "rgb_to_ir")


@dataclass(frozen=True)
class FusionCalibration:
    """Constants chosen on held-out training identities, never on test labels."""

    weight: float
    base_std: float
    descriptor_mean: float
    descriptor_std: float

    def __post_init__(self):
        if not np.isfinite([self.weight, self.base_std, self.descriptor_mean, self.descriptor_std]).all():
            raise ValueError("calibration constants must be finite")
        if self.weight < 0 or self.base_std <= 0 or self.descriptor_std <= 0:
            raise ValueError("weight must be nonnegative and standard deviations positive")


def fuse_scores(base, descriptor, query_valid, gallery_valid, calibration):
    """Return HHA + weighted spectral evidence, or exactly HHA where either side is invalid.

    Centring the spectral term means a fallback pair receives the average (zero) evidence, so
    fused and fallback pairs in one ranking remain on HHA's score scale.
    """
    base, descriptor = np.asarray(base, dtype=np.float64), np.asarray(descriptor, dtype=np.float64)
    usable = np.outer(np.asarray(query_valid, dtype=bool), np.asarray(gallery_valid, dtype=bool))
    if base.shape != descriptor.shape or base.shape != usable.shape:
        raise ValueError("score matrices and validity flags must describe the same pairs")
    evidence = (descriptor - calibration.descriptor_mean) / calibration.descriptor_std
    return np.where(usable, base + calibration.weight * calibration.base_std * evidence, base)


def _has_match(query, gallery):
    """Queries evaluate_vcm scores: a same-identity gallery item from another camera exists."""
    cameras = {}
    for pid, camera in zip(gallery["pids"], gallery["cameras"]):
        cameras.setdefault(int(pid), set()).add(int(camera))
    return np.asarray([bool(cameras.get(int(pid), set()) - {int(camera)})
                       for pid, camera in zip(query["pids"], query["cameras"])], dtype=bool)


def _take(side, keep):
    return {key: np.asarray(value)[keep] for key, value in side.items()}


def fallback_distribution(ir, rgb):
    """Count invalid tracklets on each side of both directions.

    ``ir`` and ``rgb`` map ``pids``, ``cameras`` and ``valid`` to per-tracklet arrays.
    """
    report = {}
    for name, query, gallery in zip(DIRECTIONS, (ir, rgb), (rgb, ir)):
        query_valid, gallery_valid = (np.asarray(side["valid"], dtype=bool) for side in (query, gallery))
        evaluable = _has_match(query, gallery)
        report[name] = {
            "queries": int(query_valid.size),
            "invalid_queries": int(np.sum(~query_valid)),
            "invalid_queries_evaluated": int(np.sum(~query_valid & evaluable)),
            "gallery": int(gallery_valid.size),
            "invalid_gallery": int(np.sum(~gallery_valid)),
            "fallback_pair_fraction": 1.0 - float(query_valid.mean() * gallery_valid.mean()),
        }
    return report


def _query_results(scores, query, gallery):
    """Return (first-hit rank, AP) per query; rank 0 marks a query evaluate_vcm skips.

    This is evaluate_vcm's arithmetic without its per-rank Python loop, which takes about a minute
    per direction at official size. Tests require bit-identical metrics, including under ties.
    """
    ranks, precisions = np.zeros(len(scores), dtype=np.int64), np.zeros(len(scores))
    positions = np.arange(1, len(gallery["pids"]) + 1, dtype=np.float64)
    for index, row in enumerate(scores):
        order = np.argsort(-row)
        same = gallery["pids"][order] == query["pids"][index]
        hits = same[~(same & (gallery["cameras"][order] == query["cameras"][index]))]
        if hits.any():
            ranks[index] = np.argmax(hits) + 1
            precisions[index] = (np.cumsum(hits) / positions[:len(hits)] * hits).sum() / hits.sum()
    return ranks, precisions


def _summarize(ranks, precisions, gallery_size):
    evaluated = ranks > 0
    count = int(evaluated.sum())
    result = {"queries": len(ranks), "evaluated_queries": count, "gallery": gallery_size,
              "rank1": None, "mAP": None, "cmc": None}
    if count:
        # float32, as evaluate_vcm accumulates CMC.
        cmc = {str(k): float(np.float32(np.sum(ranks[evaluated] <= k)) / np.float32(count))
               for k in (1, 5, 10, 20) if k <= gallery_size}
        result.update(rank1=cmc["1"], mAP=float(np.mean(precisions[evaluated])), cmc=cmc)
    return result


def retrieval_metrics(scores, query, gallery):
    """HHA's evaluate_vcm metrics for a [query, gallery] similarity matrix."""
    return _summarize(*_query_results(scores, query, gallery), len(gallery["pids"]))


def evaluate_protocols(base_scores, methods, ir, rgb):
    """Evaluate HHA and fused methods on the full set and on the valid subset.

    ``base_scores`` is the HHA ``[IR, RGB]`` matrix and ``methods`` yields
    ``(name, descriptor_scores, FusionCalibration)``; a generator keeps one matrix alive at a time. Each side needs ``pids``, ``cameras``, ``valid``
    and ``sampling`` (see sampling_class). Sampling strata restrict queries only and keep the
    full gallery.
    """
    ir, rgb = _take(ir, slice(None)), _take(rgb, slice(None))
    base_scores = np.asarray(base_scores, dtype=np.float64)

    def all_scores():
        yield "hha", base_scores
        for name, descriptor_scores, calibration in methods:
            yield name, fuse_scores(base_scores, descriptor_scores, ir["valid"], rgb["valid"], calibration)
            del descriptor_scores  # release this method before the next one is computed

    sections = ("full", "valid_subset", "full_by_query_sampling")
    report = {section: {direction: {} for direction in DIRECTIONS} for section in sections}
    report["fallback"] = fallback_distribution(ir, rgb)
    for name, scores in all_scores():
        if name in report["full"][DIRECTIONS[0]]:
            raise ValueError("method names must be unique and hha is reserved for the baseline")
        for direction, query, gallery in zip(DIRECTIONS, (ir, rgb), (rgb, ir)):
            matrix = scores if direction == DIRECTIONS[0] else scores.T
            query_keep, gallery_keep = query["valid"].astype(bool), gallery["valid"].astype(bool)
            ranks, precisions = _query_results(matrix, query, gallery)
            size = len(gallery["pids"])
            full = report["full"][direction][name] = _summarize(ranks, precisions, size)
            report["full_by_query_sampling"][direction][name] = {
                str(kind): _summarize(ranks[query["sampling"] == kind], precisions[query["sampling"] == kind], size)
                for kind in np.unique(query["sampling"])}
            # Without invalid tracklets the subset is the full set; do not rank it twice.
            report["valid_subset"][direction][name] = dict(full) if query_keep.all() and gallery_keep.all() else (
                retrieval_metrics(matrix[np.ix_(query_keep, gallery_keep)], _take(query, query_keep),
                                  _take(gallery, gallery_keep)))
        del scores, matrix
    return report


def sampling_class(positions):
    """Classify positive-duration intervals as none, uniform or nonuniform."""
    from tools.spectral_intervals import TemporalIntervals

    steps = np.zeros((len(positions) - 1, 1))
    intervals = TemporalIntervals.from_positions(steps, positions, "displacement")
    if not len(intervals.values):
        return "none"
    return "uniform" if intervals.is_uniform else "nonuniform"


def vcm_test_census(info_dir, min_tracklet_length, sequence_length=6):
    """Describe test sampling from VCM metadata alone; no image or label tuning is involved.

    HHA's loader keeps tracklets of at least 12 frames. Use 1 for the extended, non-official set.
    """
    from data_loader.sampling import video_test_indices

    tracks = np.loadtxt(os.path.join(info_dir, "track_test_info.txt"), dtype=np.int64, ndmin=2)
    query_indices = np.loadtxt(os.path.join(info_dir, "query_IDX.txt"), dtype=np.int64).reshape(-1) - 1
    is_query = np.zeros(len(tracks), dtype=bool)
    is_query[query_indices] = True
    if set(tracks[is_query, 0]) != {1} or set(tracks[~is_query, 0]) != {2}:
        raise ValueError("expected official VCM coding: IR (1) in query_IDX and RGB (2) elsewhere")
    lengths = tracks[:, 2] - tracks[:, 1] + 1
    kept = lengths >= min_tracklet_length
    sampling = np.asarray([sampling_class(video_test_indices(int(length), sequence_length)) for length in lengths])
    sides = [{"pids": tracks[mask, 3], "cameras": tracks[mask, 4], "valid": sampling[mask] != "none",
              "sampling": sampling[mask]} for mask in (kept & is_query, kept & ~is_query)]
    return {
        "min_tracklet_length": min_tracklet_length,
        "tracklets": int(kept.sum()),
        "excluded_by_length": int(np.sum(~kept)),
        "sampling": {name: dict(sorted(Counter(side["sampling"].tolist()).items()))
                     for name, side in zip(("ir", "rgb"), sides)},
        "fallback": fallback_distribution(*sides),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU-only census of VCM test sampling and spectral fallbacks")
    parser.add_argument("--info-dir", required=True)
    arguments = parser.parse_args()
    print(json.dumps({name: vcm_test_census(arguments.info_dir, length)
                      for name, length in (("official", 12), ("extended", 1))}, indent=2))
