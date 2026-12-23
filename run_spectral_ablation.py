"""Run the approved spectral ablation on cached HHA features. CPU only; no model is loaded.

Every method shares the same cached features, query/gallery split and evaluator. Fusion constants
come from training identities only; test labels are read solely by the final evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

from geospec_benchmark import split_identities
from tools.feature_cache import (
    PROTOCOL_MIN_LENGTH, REPOSITORY, load_feature_cache, require_compatible, sha256_file, sha256_sources,
)
from tools.spectral_intervals import (
    IntervalSpectralConfig, geometry_v1_intervals, interval_spectral_descriptor, matched_time_domain_descriptor,
    shuffle_intervals,
)
from tools.spectral_protocol import (
    DIRECTIONS, FusionCalibration, evaluate_protocols, fuse_scores, retrieval_metrics, sampling_class,
)

DEFAULT_CONFIG = os.path.join(REPOSITORY, "configs", "spectral_ablation.json")
RUNNER_SOURCES = ("run_spectral_ablation.py", "geospec_benchmark.py", "tools/spectral_intervals.py",
                  "tools/spectral_protocol.py", "tools/eval_metrics.py", "tools/feature_cache.py")


def load_geometry():
    """Return (GeometryConfig, transported_temporal_vectors, source hash) from research/geometry."""
    try:
        import geometry
    except ImportError as error:
        raise RuntimeError("spectral arms need the geometry package on PYTHONPATH: export it from commit d76fb31 (see README)") from error
    root = os.path.dirname(os.path.abspath(geometry.__file__))
    return geometry.GeometryConfig, geometry.transported_temporal_vectors, sha256_sources(root, ("*.py",))


class TrackletSet:
    """One cache split into IR and RGB sides, in cache order."""

    def __init__(self, cache):
        self.cache = cache
        self.positions = [np.asarray(row["sampled_frame_indices"], dtype=np.float64) for row in cache.metadata]
        sampling = np.asarray([sampling_class(positions) for positions in self.positions])
        modality = np.asarray([row["modality"] for row in cache.metadata])
        if set(modality.tolist()) != {0, 1}:
            raise ValueError("cache must contain RGB (0) and IR (1) tracklets")
        self.rows = {"ir": np.flatnonzero(modality == 1), "rgb": np.flatnonzero(modality == 0)}
        columns = {"pids": np.asarray([row["pid"] for row in cache.metadata]),
                   "cameras": np.asarray([row["camera"] for row in cache.metadata]),
                   "valid": sampling != "none", "sampling": sampling}
        self.sides = {name: {key: value[rows] for key, value in columns.items()} for name, rows in self.rows.items()}
        self.base_scores = self.score(cache.arrays["retrieval_embedding"])
        self._intervals = (None, None)

    def score(self, vectors):
        """Raw dot products in float64, exactly as test_vcm scores HHA embeddings."""
        vectors = np.asarray(vectors, dtype=np.float64)
        return vectors[self.rows["ir"]] @ vectors[self.rows["rgb"]].T

    def intervals(self, arm, geometry):
        """Compute geometry once per stream and control; consecutive arms share it."""
        key = (arm["feature_stream"], arm["geometry"])
        if self._intervals[0] != key:
            self._intervals = (None, None)
            config_class, transported_temporal_vectors, _ = geometry
            representation = {"frame_cls": "euclidean_cls", "hyperbolic_temporal": "poincare_ball"}[key[0]]
            config = config_class(representation, temporal_position_kind="frame_indices", descriptor=key[1])
            self._intervals = (key, [geometry_v1_intervals(features, positions, config, transported_temporal_vectors)
                                     for features, positions in zip(self.cache.arrays[key[0]], self.positions)])
        return self._intervals[1]

    def descriptor_scores(self, arm, config, geometry, shuffle_seed=None):
        """Return (scores, number of valid tracklets the shuffle could not change)."""
        rows, ineffective = [], 0
        for meta, intervals in zip(self.cache.metadata, self.intervals(arm, geometry)):
            if arm["kind"] == "time_shuffle":
                # Seeded per tracklet, so the order of tracklets or arms cannot change the result.
                name = "{}:{}:{}".format(shuffle_seed, self.cache.manifest["dataset_split"], meta["tracklet_id"])
                seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")
                intervals, effective = shuffle_intervals(intervals, np.random.RandomState(seed % 2 ** 32))
                ineffective += int(len(intervals.values) > 0 and not effective)
            if arm["kind"] == "matched_time_domain":
                rows.append(matched_time_domain_descriptor(intervals, config)[0])
            else:
                rows.append(interval_spectral_descriptor(intervals, config).descriptor)
        return self.score(np.stack(rows)), ineffective


def _select(side, keep):
    return {key: value[keep] for key, value in side.items()}


class Calibrator:
    """Choose fusion constants from a training cache, using two disjoint halves of its identities."""

    def __init__(self, tracklets, settings):
        if tracklets.cache.manifest["dataset_split"] != "train":
            raise ValueError("calibration accepts training identities only")
        self.tracklets, self.weights = tracklets, sorted(settings["fusion_weights"])
        ir, rgb = tracklets.sides["ir"], tracklets.sides["rgb"]
        identities = set(ir["pids"].tolist()) & set(rgb["pids"].tolist())
        self.fit_ids, self.selection_ids = split_identities(identities, settings["identity_split_seed"])
        self.fit = np.ix_(*(np.isin(side["pids"], list(self.fit_ids)) & side["valid"] for side in (ir, rgb)))
        keep = [np.isin(side["pids"], list(self.selection_ids)) for side in (ir, rgb)]
        self.selection, self.selection_sides = np.ix_(*keep), [_select(s, k) for s, k in zip((ir, rgb), keep)]

    def __call__(self, descriptor_scores):
        base = self.tracklets.base_scores
        moments = (base[self.fit].std(), descriptor_scores[self.fit].mean(), descriptor_scores[self.fit].std())
        candidates = [FusionCalibration(weight, *(float(value) for value in moments)) for weight in self.weights]
        ir, rgb = self.selection_sides
        curve = []
        for candidate in candidates:
            scores = fuse_scores(base[self.selection], descriptor_scores[self.selection], ir["valid"], rgb["valid"],
                                 candidate)
            curve.append((retrieval_metrics(scores, ir, rgb)["mAP"] + retrieval_metrics(scores.T, rgb, ir)["mAP"]) / 2)
        best = candidates[int(np.argmax(curve))]  # argmax keeps the first, hence smallest, weight on ties
        return best, {"weight": best.weight, "base_std": best.base_std, "descriptor_mean": best.descriptor_mean,
                      "descriptor_std": best.descriptor_std,
                      "selection_mAP": {str(c.weight): value for c, value in zip(candidates, curve)}}


def check_baseline(result, report_path, tolerance=1e-3):
    """Compare cached HHA metrics with evaluate_baseline.py output; the cache is wrong if they differ."""
    with open(report_path, encoding="utf-8") as handle:
        reference = json.load(handle)
    differences = {"{}.{}".format(direction, metric):
                   abs(result["full"][direction]["hha"][metric] - reference[direction][metric])
                   for direction in DIRECTIONS for metric in ("rank1", "mAP")}
    if max(differences.values()) > tolerance:
        raise RuntimeError("cached HHA does not reproduce {}: {}".format(report_path, differences))
    return differences


def run(plan, train_cache_dir, test_cache_dir, protocol, geometry=None, baseline_report=None):
    settings = plan["protocols"][protocol]
    if settings["min_tracklet_length"] != PROTOCOL_MIN_LENGTH[protocol]:
        raise ValueError("ablation config redefines the {} protocol".format(protocol))
    if baseline_report and protocol != "official":
        raise ValueError("the HHA baseline report applies to the official protocol only")
    # Training always uses HHA's own length rule, whichever test protocol is reported.
    train_cache = load_feature_cache(train_cache_dir, "train", PROTOCOL_MIN_LENGTH["official"])
    test_cache = load_feature_cache(test_cache_dir, "test", PROTOCOL_MIN_LENGTH[protocol])
    require_compatible(train_cache, test_cache)
    defaults = plan["spectral_defaults"]
    if test_cache.manifest["sequence_length"] != defaults["reference_interval_count"] + 1:
        raise ValueError("cache sequence length does not match reference_interval_count")
    arms = [arm for arm in plan["arms"] if arm["kind"] != "baseline"]
    if any(arm["kind"] not in ("spectral", "matched_time_domain", "time_shuffle") for arm in arms):
        raise ValueError("unknown ablation arm kind")
    if arms and geometry is None:
        geometry = load_geometry()

    train, test = TrackletSet(train_cache), TrackletSet(test_cache)
    calibrate = Calibrator(train, plan["calibration"])
    records = {}

    def methods():
        for arm in arms:
            config = IntervalSpectralConfig(**dict(defaults, **arm.get("overrides", {})))
            for seed in arm["shuffle_seeds"] if arm["kind"] == "time_shuffle" else (None,):
                name = arm["name"] if seed is None else "{}/seed{}".format(arm["name"], seed)
                # Fixed before any test descriptor of this arm is scored.
                calibration, record = calibrate(train.descriptor_scores(arm, config, geometry, seed)[0])
                scores, ineffective = test.descriptor_scores(arm, config, geometry, seed)
                records[name] = {"arm": arm, "spectral_config": config.to_dict(), "calibration": record}
                if seed is not None:
                    records[name].update(shuffle_seed=seed, unshuffled_test_tracklets=ineffective)
                yield name, scores, calibration
                del scores  # at most one arm's score matrix is alive

    result = evaluate_protocols(test.base_scores, methods(), test.sides["ir"], test.sides["rgb"])
    result.update({
        "protocol": dict(settings, name=protocol),
        "label": "PRIMARY: official HHA protocol" if settings["primary"]
                 else "EXTENDED: all test tracklets, not comparable with published HHA results",
        "methods": records,
        "calibration_identities": {"source": "train cache only", "fit": len(calibrate.fit_ids),
                                   "selection": len(calibrate.selection_ids)},
        "caveat": "HHA was trained on all calibration identities, so their HHA scores are optimistic and "
                  "may bias the selected fusion weights towards HHA.",
        "provenance": {
            "compatibility": test_cache.manifest["compatibility"],
            "train_manifest_sha256": sha256_file(os.path.join(train_cache_dir, "cache_manifest.json")),
            "test_manifest_sha256": sha256_file(os.path.join(test_cache_dir, "cache_manifest.json")),
            "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
            "runner_source_sha256": sha256_sources(REPOSITORY, RUNNER_SOURCES),
            "geometry_source_sha256": geometry[2] if geometry else None,
        },
    })
    if baseline_report:
        result["baseline_report_difference"] = check_baseline(result, baseline_report)
    return result


def summary(result):
    lines = [result["label"], "{:<32}{:>8}{:>18}{:>18}".format("method", "weight", "IR->RGB R1/mAP", "RGB->IR R1/mAP")]
    for name in result["full"][DIRECTIONS[0]]:
        weight = result["methods"][name]["calibration"]["weight"] if name in result["methods"] else None
        cells = ["{:.2%}/{:.2%}".format(result["full"][d][name]["rank1"], result["full"][d][name]["mAP"])
                 for d in DIRECTIONS]
        lines.append("{:<32}{:>8}{:>18}{:>18}".format(name, "-" if weight is None else weight, *cells))
    return "\n".join(lines)


def main(args):
    output = os.path.join(args.output_dir, "spectral_ablation_{}.json".format(args.protocol))
    if os.path.exists(output):
        raise RuntimeError("{} already exists; use a new output directory".format(output))
    with open(args.config, encoding="utf-8") as handle:
        plan = json.load(handle)
    result = run(plan, args.train_cache, args.test_cache, args.protocol, baseline_report=args.baseline_report)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
    print(summary(result))
    print("Wrote {}".format(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spectral ablation on cached HHA features (CPU only)")
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--test-cache", required=True)
    parser.add_argument("--protocol", choices=tuple(PROTOCOL_MIN_LENGTH), default="official")
    parser.add_argument("--baseline-report", default=None, help="evaluate_baseline.py JSON that cached HHA must match")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", required=True)
    main(parser.parse_args())
