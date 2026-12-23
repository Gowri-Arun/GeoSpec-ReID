"""CPU-only, training-cache-only GeoSpec-ReID feasibility benchmark.

This analysis never loads or changes HHA, trains a model, or reads the official
test split.  Results are explicitly in-cache feasibility evidence only.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import time
import tracemalloc

import numpy as np

CURVATURE = 1.0  # network/model.py constructs PoincareBall with c=1.0.
SPLIT_SEEDS = (1103, 2203, 3303)
PRIMARY = "sampling_aware_geodesic_fft_fused"
BASELINE = "original_hha_raw"
TANGENT_CONTROL = "sampling_aware_origin_tangent_fft_fused"
TIME_CONTROL = "geodesic_time_domain_fused"


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# These equations intentionally mirror model_hyperbolic_poincare/manifolds/poincare.py.
def mobius_add(x, y, c=CURVATURE):
    x2, y2 = np.sum(x * x, -1, keepdims=True), np.sum(y * y, -1, keepdims=True)
    xy = np.sum(x * y, -1, keepdims=True)
    return ((1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y) / np.maximum(
        1 + 2 * c * xy + c * c * x2 * y2, 1e-15)


def artanh(x):
    return np.arctanh(np.clip(x, -1 + 1e-15, 1 - 1e-15))


def conformal_factor(x, c=CURVATURE):
    return 2.0 / np.maximum(1.0 - c * np.sum(x * x, -1, keepdims=True), 1e-15)


def logmap(x, y, c=CURVATURE):
    sub = mobius_add(-x, y, c)
    norm = np.maximum(np.linalg.norm(sub, axis=-1, keepdims=True), 1e-15)
    return 2 * artanh(np.sqrt(c) * norm) * sub / (np.sqrt(c) * conformal_factor(x, c) * norm)


def logmap0(x, c=CURVATURE):
    norm = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-15)
    return artanh(np.sqrt(c) * norm) * x / (np.sqrt(c) * norm)


def expmap0(u, c=CURVATURE):
    norm = np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-15)
    return np.tanh(np.sqrt(c) * norm) * u / (np.sqrt(c) * norm)


def _gyration(u, v, w, c=CURVATURE):
    u2, v2 = np.sum(u * u, -1, keepdims=True), np.sum(v * v, -1, keepdims=True)
    uv, uw, vw = (np.sum(a * b, -1, keepdims=True) for a, b in ((u, v), (u, w), (v, w)))
    a = -c * c * uw * v2 + c * vw + 2 * c * c * uv * vw
    b = -c * c * vw * u2 - c * uw
    return w + 2 * (a * u + b * v) / np.maximum(1 + 2 * c * uv + c * c * u2 * v2, 1e-15)


def ptransp(x, y, u, c=CURVATURE):
    return _gyration(y, -x, u, c) * conformal_factor(x, c) / conformal_factor(y, c)


def inner(x, u, v):
    return np.sum(u * v, -1) * conformal_factor(x).squeeze(-1) ** 2


def validate_hyperbolic(points):
    if not np.isfinite(points).all() or np.max(np.linalg.norm(points, axis=-1)) >= 1 / math.sqrt(CURVATURE):
        raise ValueError("hyperbolic_temporal has non-finite or out-of-ball points")


def temporal_positions(record, timestamp_map):
    """Use verified values only; cached filenames are deliberately never parsed."""
    if timestamp_map is not None:
        values = timestamp_map.get(record["tracklet_id"])
        if values is None or len(values) != 6:
            raise ValueError("timestamp sidecar requires six values for every tracklet")
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all() or np.any(np.diff(values) < 0):
            raise ValueError("timestamps must be finite and nondecreasing")
        return values, "verified_timestamps"
    values = np.asarray(record["sampled_frame_indices"], dtype=np.float64)
    if len(values) != 6 or np.any(np.diff(values) < 0):
        raise ValueError("sampled_frame_indices must be six nondecreasing positions")
    return values, "sampled_frame_indices"


def interval_rates(values, positions):
    """Drop zero-duration intervals rather than inventing a duration or velocity."""
    delta = np.diff(values, axis=0)
    duration = np.diff(positions)
    keep = duration > 0
    return delta[keep] / duration[keep, None], keep


def spectral_parts(displacements, centers=None, span=None):
    """Four bins are all that a zero-padded five-interval, six-frame sequence supports.

    Zero padding standardizes dimensions; it creates no extra frequency information.
    """
    dimension = displacements.shape[-1]
    if not len(displacements):
        full = np.zeros((4, dimension), dtype=np.float64)
    elif centers is None:
        full = np.fft.rfft(displacements, n=6, axis=0)
    else:
        if span <= 0:
            full = np.zeros((4, dimension), dtype=np.complex128)
        else:
            normalized = (centers - centers.min()) / span
            full = np.exp(-2j * np.pi * np.outer(np.arange(4), normalized)) @ displacements
    magnitude = np.abs(full)
    return magnitude[0].reshape(-1), magnitude[1:].reshape(-1), magnitude.reshape(-1)


def descriptor_set(record, timestamp_map=None):
    frames, hyp = record["frame_cls"].astype(np.float64), record["hyperbolic_temporal"].astype(np.float64)
    validate_hyperbolic(hyp)
    positions, source = temporal_positions(record, timestamp_map)
    euclidean, keep = interval_rates(frames, positions)
    tangent, _ = interval_rates(logmap0(hyp), positions)
    transported = ptransp(hyp[:-1], np.zeros_like(hyp[:-1]), logmap(hyp[:-1], hyp[1:]))
    duration = np.diff(positions)[keep, None]
    geodesic = transported[keep] / duration
    def parts(x, sampling_aware):
        if sampling_aware and len(x):
            mids = (positions[:-1][keep] + positions[1:][keep]) / 2
            return spectral_parts(x, mids, positions[-1] - positions[0])
        return spectral_parts(x)
    tan_dc, tan_non_dc, tan_full = parts(tangent, False)
    geo_dc, geo_non_dc, geo_full = parts(geodesic, False)
    _, _, euclidean_full = parts(euclidean, False)
    stan_dc, stan_non_dc, stan_full = parts(tangent, True)
    sgeo_dc, sgeo_non_dc, sgeo_full = parts(geodesic, True)
    shuffled = geodesic[[len(geodesic) - 1 - i for i in range(len(geodesic))]]
    return {
        "original_hha_raw": record["retrieval_embedding"].astype(np.float64),
        "euclidean_frame": frames.mean(0),
        "euclidean_displacement_fft": euclidean_full,
        "origin_tangent_fft": tan_full, "geodesic_pt_fft": geo_full,
        "sampling_aware_origin_tangent_fft": stan_full, "sampling_aware_geodesic_fft": sgeo_full,
        "origin_tangent_dc": tan_dc, "origin_tangent_non_dc": tan_non_dc,
        "geodesic_dc": geo_dc, "geodesic_non_dc": geo_non_dc,
        "geodesic_time_domain": geodesic.reshape(-1),
        "geodesic_reversed_order_fft": spectral_parts(shuffled)[2],
        # Dimension-matched non-spectral control: repeated mean rate, not a magnitude-invariant sign flip.
        "geodesic_mean_rate_repeated": np.tile(geodesic.mean(0) if len(geodesic) else np.zeros(hyp.shape[1]), 4),
    }, source, bool(np.all(np.diff(positions) > 0)), int(np.sum(~keep))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_cache(cache_dir, timestamp_map=None):
    manifest_path = os.path.join(cache_dir, "cache_manifest.json")
    if not os.path.exists(manifest_path):
        raise ValueError("cache_manifest.json is required; re-extract to prevent stale or mixed cache runs")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    required = ("format_version", "checkpoint_sha256", "dataset_split", "sequence_length", "chunks", "extraction")
    if any(key not in manifest for key in required) or manifest["format_version"] != "hha_diagnostic_cache_v2":
        raise ValueError("invalid cache manifest")
    if manifest["dataset_split"] != "train" or manifest["sequence_length"] != 6 or not manifest["checkpoint_sha256"]:
        raise ValueError("cache is not a six-frame training extraction with checkpoint provenance")
    chunks = sorted(name for name in os.listdir(cache_dir) if name.endswith(".npz"))
    if chunks != sorted(manifest["chunks"]):
        raise ValueError("cache chunks differ from manifest; stale or mixed extraction run")
    records, sources, seen = [], set(), set()
    for name in chunks:
        stem, json_path = os.path.splitext(name)[0], os.path.join(cache_dir, os.path.splitext(name)[0] + ".json")
        if not os.path.exists(json_path):
            raise ValueError("missing metadata for {}".format(name))
        arrays = np.load(os.path.join(cache_dir, name))
        with open(json_path, encoding="utf-8") as handle:
            metadata = json.load(handle)
        required_arrays = ("frame_cls", "hyperbolic_temporal", "retrieval_embedding")
        if any(key not in arrays for key in required_arrays) or any(arrays[key].shape[0] != len(metadata) for key in required_arrays):
            raise ValueError("chunk metadata/array alignment failure in {}".format(stem))
        for index, meta in enumerate(metadata):
            if any(key not in meta for key in ("pid", "modality", "camera", "tracklet_id", "sampled_frame_indices")):
                raise ValueError("incomplete metadata in {}".format(stem))
            if meta["tracklet_id"] in seen:
                raise ValueError("duplicate tracklet_id in cache")
            seen.add(meta["tracklet_id"])
            record = dict(meta)
            for key in required_arrays:
                record[key] = arrays[key][index]
                if not np.isfinite(record[key]).all():
                    raise ValueError("non-finite {} in {}".format(key, stem))
            if record["frame_cls"].shape != (6, 768) or record["hyperbolic_temporal"].shape != (6, 768) or record["retrieval_embedding"].shape != (1536,):
                raise ValueError("unexpected HHA diagnostic shape in {}".format(stem))
            record["pid"], record["modality"], record["camera"] = int(record["pid"]), int(record["modality"]), int(record["camera"])
            record["descriptors"], source, record["six_unique_frames"], record["zero_duration_intervals"] = descriptor_set(record, timestamp_map)
            sources.add(source); records.append(record)
    if len(sources) != 1:
        raise ValueError("mixed temporal provenance is not allowed")
    return records, sources.pop(), manifest


def eligible_identities(records):
    grouped = {}
    for record in records:
        grouped.setdefault(record["pid"], []).append(record)
    return {pid: rows for pid, rows in grouped.items() if {row["modality"] for row in rows} == {0, 1}}


def split_identities(pids, seed):
    values = np.asarray(sorted(pids)); rng = np.random.RandomState(seed); rng.shuffle(values)
    middle = len(values) // 2
    if middle < 2 or len(values) - middle < 2:
        raise ValueError("need at least four complete training identities")
    return set(values[:middle]), set(values[middle:])


def direction_scores(records, descriptor, query_modality, gallery_modality, alpha=None, stats=None):
    query = [r for r in records if r["modality"] == query_modality]
    gallery = [r for r in records if r["modality"] == gallery_modality]
    qx, gx = np.stack([r["descriptors"][descriptor] for r in query]), np.stack([r["descriptors"][descriptor] for r in gallery])
    score = qx @ gx.T if descriptor == BASELINE else l2(qx) @ l2(gx).T
    if alpha is not None:
        bq = np.stack([r["descriptors"][BASELINE] for r in query]); bg = np.stack([r["descriptors"][BASELINE] for r in gallery])
        bmean, bstd, dmean, dstd = stats
        score = alpha * ((bq @ bg.T - bmean) / bstd) + (1 - alpha) * ((score - dmean) / dstd)
    return score, query, gallery


def query_metrics(scores, query, gallery):
    per_id, query_rows, skipped = {}, [], 0
    for index, row in enumerate(query):
        keep = np.asarray([not (g["pid"] == row["pid"] and g["camera"] == row["camera"]) for g in gallery])
        labels = np.asarray([g["pid"] == row["pid"] for g in gallery])[keep]
        if not labels.any():
            skipped += 1; continue
        ranked = labels[np.argsort(-scores[index, keep], kind="mergesort")]
        hits = np.flatnonzero(ranked) + 1
        rank1, ap = float(ranked[0]), float(np.mean(np.arange(1, len(hits) + 1) / hits))
        per_id.setdefault(row["pid"], []).append((rank1, ap)); query_rows.append((row["pid"], rank1, ap))
    identity = {pid: np.mean(values, axis=0) for pid, values in per_id.items()}
    return identity, query_rows, skipped


def official_metrics(scores, query, gallery):
    # Same camera filtering, stable descending ranking, CMC and AP definitions as evaluate_vcm.
    _, rows, skipped = query_metrics(scores, query, gallery)
    return float(np.mean([row[1] for row in rows])), float(np.mean([row[2] for row in rows])), len(rows), skipped


def tune_alpha(dev, descriptor):
    if descriptor == BASELINE: return None, None
    raw = []
    for direction in ((1, 0), (0, 1)):
        base, _, _ = direction_scores(dev, BASELINE, *direction); desc, _, _ = direction_scores(dev, descriptor, *direction)
        raw.append((base.mean(), max(base.std(), 1e-12), desc.mean(), max(desc.std(), 1e-12)))
    stats, best = tuple(np.mean(raw, axis=0)), (-np.inf, 0.0)
    for alpha in np.linspace(0, 1, 21):
        values = []
        for direction in ((1, 0), (0, 1)):
            score, q, g = direction_scores(dev, descriptor, *direction, alpha, stats)
            identity, _, _ = query_metrics(score, q, g); values.append(np.mean([x[1] for x in identity.values()]))
        if np.mean(values) > best[0]: best = (float(np.mean(values)), float(alpha))
    return best[1], stats


def bootstrap_difference(candidate, reference, seed, iterations):
    pids = np.asarray(sorted(set(candidate) & set(reference)))
    if not len(pids): raise ValueError("no paired validation identities")
    values = np.asarray([candidate[pid] - reference[pid] for pid in pids])
    rng = np.random.RandomState(seed); samples = np.empty(iterations)
    for i in range(iterations): samples[i] = values[rng.randint(len(values), size=len(values))].mean()
    return float(values.mean()), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5)), int(len(pids))


def evaluate(records, descriptors, seed, iterations, unique_only=False):
    dev_ids, val_ids = split_identities(eligible_identities(records), seed)
    select = lambda rows, ids: [r for r in rows if r["pid"] in ids and (not unique_only or r["six_unique_frames"])]
    dev, validation = select(records, dev_ids), select(records, val_ids)
    if len(eligible_identities(validation)) < 2: return [], {}
    rows, preserved = [], {}
    for descriptor in descriptors:
        alpha, stats = tune_alpha(dev, descriptor)
        variants = [(descriptor, None, None)] if descriptor == BASELINE else [(descriptor, None, None), (descriptor + "_fused", alpha, stats)]
        for method, use_alpha, use_stats in variants:
            directions, combined = [], {}
            for direction in ((1, 0), (0, 1)):
                score, query, gallery = direction_scores(validation, descriptor, *direction, use_alpha, use_stats)
                identity, qrows, skipped = query_metrics(score, query, gallery)
                off_rank1, off_map, valid, off_skipped = official_metrics(score, query, gallery)
                directions.append((identity, off_rank1, off_map, valid, skipped, off_skipped))
                for pid, value in identity.items(): combined.setdefault(pid, []).append(value)
            identity = {pid: np.mean(value, axis=0) for pid, value in combined.items()}
            rank = {pid: value[0] for pid, value in identity.items()}; maps = {pid: value[1] for pid, value in identity.items()}
            row = {"split_seed": seed, "subset": "six_unique_frames" if unique_only else "all_tracklets", "method": method,
                   "fusion_alpha": use_alpha, "identity_rank1": float(np.mean(list(rank.values()))), "identity_map": float(np.mean(list(maps.values()))),
                   "official_ir_to_rgb_rank1": directions[0][1], "official_ir_to_rgb_map": directions[0][2],
                   "official_rgb_to_ir_rank1": directions[1][1], "official_rgb_to_ir_map": directions[1][2],
                   "ir_to_rgb_valid_queries": directions[0][3], "rgb_to_ir_valid_queries": directions[1][3],
                   "ir_to_rgb_skipped_queries": directions[0][4], "rgb_to_ir_skipped_queries": directions[1][4],
                   "camera_filter_skipped_ir_to_rgb": directions[0][5], "camera_filter_skipped_rgb_to_ir": directions[1][5],
                   "validation_identities": len(identity), "descriptor_dim": int(validation[0]["descriptors"][descriptor].size), "learned_parameters": 0}
            rows.append(row); preserved[method] = {pid: float(value[1]) for pid, value in identity.items()}
    return rows, preserved


def paired_comparisons(preserved_by_split, iterations):
    comparisons = []
    for seed, metrics in preserved_by_split.items():
        for reference in (BASELINE, TANGENT_CONTROL, TIME_CONTROL):
            if PRIMARY in metrics and reference in metrics:
                mean, low, high, count = bootstrap_difference(metrics[PRIMARY], metrics[reference], seed + len(reference), iterations)
                comparisons.append({"split_seed": seed, "candidate": PRIMARY, "reference": reference, "metric": "identity_map", "mean_difference": mean, "ci_low": low, "ci_high": high, "paired_identities": count})
    return comparisons


def decision(rows, comparisons):
    reasons, split_status, baseline_differences = [], [], []
    for seed in SPLIT_SEEDS:
        current = [r for r in rows if r["split_seed"] == seed and r["subset"] == "all_tracklets"]
        by_method = {r["method"]: r for r in current}
        checks = [c for c in comparisons if c["split_seed"] == seed]
        base = next((c for c in checks if c["reference"] == BASELINE), None)
        controls = [c for c in checks if c["reference"] in (TANGENT_CONTROL, TIME_CONTROL)]
        direction_ok = PRIMARY in by_method and BASELINE in by_method and all(
            by_method[PRIMARY][key] > by_method[BASELINE][key] for key in ("official_ir_to_rgb_map", "official_rgb_to_ir_map"))
        passed = base is not None and base["mean_difference"] >= .01 and base["ci_low"] > 0 and len(controls) == 2 and all(c["mean_difference"] > 0 for c in controls) and direction_ok
        if base is not None: baseline_differences.append(base["mean_difference"])
        split_status.append(passed)
        if not passed: reasons.append("split {} failed one or more predefined criteria".format(seed))
    if all(split_status): return "GO", ["all predetermined splits met the 1-point, paired-CI, control, and direction criteria"]
    if baseline_differences and all(value < .01 for value in baseline_differences):
        return "NO-GO", reasons + ["the candidate failed the predefined practical 1-point mAP threshold in every split"]
    return "INCONCLUSIVE", reasons + ["criteria were not consistent across predetermined splits"]


def write_plot(rows, path):
    methods = sorted(set(r["method"] for r in rows if r["subset"] == "all_tracklets"))
    values = [np.mean([r["identity_map"] for r in rows if r["method"] == method and r["subset"] == "all_tracklets"]) for method in methods]
    bars = []
    for i, (method, value) in enumerate(zip(methods, values)):
        x, h = 70 + i * (850 / max(1, len(values))), value * 260
        bars.extend(['<rect x="{:.1f}" y="{:.1f}" width="35" height="{:.1f}" fill="#275d8c"/>'.format(x, 340 - h, h), '<text x="{:.1f}" y="370" font-size="8" transform="rotate(35 {:.1f} 370)">{}</text>'.format(x, x, method)])
    with open(path, "w", encoding="utf-8") as handle: handle.write('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="420"><text x="30" y="30" font-size="18">Training-cache identity mAP</text><line x1="40" y1="340" x2="950" y2="340" stroke="black"/>{}</svg>'.format("".join(bars)))


def main(args):
    started = time.perf_counter(); tracemalloc.start()
    timestamp_map = json.load(open(args.timestamp_sidecar, encoding="utf-8")) if args.timestamp_sidecar else None
    records, source, manifest = load_cache(args.cache_dir, timestamp_map)
    descriptors, rows, preserved = list(records[0]["descriptors"]), [], {}
    for seed in SPLIT_SEEDS:
        split_rows, split_preserved = evaluate(records, descriptors, seed, args.bootstrap_iterations)
        rows.extend(split_rows); preserved[seed] = split_preserved
        unique_rows, _ = evaluate(records, descriptors, seed, args.bootstrap_iterations, unique_only=True); rows.extend(unique_rows)
    comparisons = paired_comparisons(preserved, args.bootstrap_iterations)
    assessment, reasons = decision(rows, comparisons)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "results.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    _, peak = tracemalloc.get_traced_memory()
    summary = {"warning": "Training-cache feasibility evidence only, not official-test evidence or novelty confirmation.", "assessment": assessment, "assessment_reasons": reasons, "cache_provenance": manifest, "temporal_position_source": source, "curvature": CURVATURE, "split_seeds": SPLIT_SEEDS, "runtime_seconds": time.perf_counter() - started, "peak_python_tracemalloc_mb": peak / 1024 ** 2, "six_unique_frame_tracklets": int(sum(r["six_unique_frames"] for r in records)), "zero_duration_intervals_excluded": int(sum(r["zero_duration_intervals"] for r in records)), "paired_identity_comparisons": comparisons, "identity_map_by_split": preserved, "rows": rows}
    with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as handle: json.dump(summary, handle, indent=2)
    write_plot(rows, os.path.join(args.output_dir, "comparison_map.svg"))
    with open(os.path.join(args.output_dir, "hypothesis_report.md"), "w", encoding="utf-8") as handle:
        handle.write("# GeoSpec-ReID Feasibility Report\n\n**{}**\n\n{}\n\n".format(assessment, " ".join(reasons)))
        handle.write("This is not an unseen-identity generalization result: although fusion tuning is identity-disjoint, every identity comes from the pretrained backbone's training cache and may already have been learned by HHA. Overlapping validation identities across the three fixed splits are not pooled as independent experiments; paired CIs are reported per split.\n\n")
        handle.write("The sequence has only six frames/five intervals. Zero padding fixes a four-bin descriptor size but adds no spectral resolution. Filenames were never treated as timestamps; zero-duration intervals were excluded rather than clamped. `results.csv` reports all-tracklet and six-unique-frame subsets, official-style query metrics, identity metrics, valid/skipped counts, and camera filtering.\n")
    print(json.dumps({"output_dir": args.output_dir, "assessment": assessment, "runtime_seconds": summary["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU-only cached-feature GeoSpec-ReID feasibility benchmark")
    parser.add_argument("--cache-dir", required=True); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--timestamp-sidecar", default=None, help="JSON {tracklet_id: six verified timestamps}; filenames are never parsed")
    parser.add_argument("--bootstrap-iterations", type=int, default=1000)
    main(parser.parse_args())
