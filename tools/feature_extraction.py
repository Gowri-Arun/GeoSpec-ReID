import json
import os
import hashlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data_loader.sampling import video_test_indices
from data_loader.vcm_dataloader import read_image


class TrainingTrackletDataset(Dataset):
    """Deterministic, training-only tracklet view for diagnostic extraction."""
    def __init__(self, samples, transform, sequence_length, limit=None):
        records = []
        for modality, name, tracklets in ((0, "rgb", samples.train_rgb), (1, "ir", samples.train_ir)):
            for index, (paths, pid, camid) in enumerate(tracklets):
                records.append({
                    "paths": paths, "pid": int(pid), "camera": int(camid), "modality": modality,
                    "tracklet_id": "{}:{}".format(name, index),
                })
        self.records = _identity_stratified(records, limit)
        self.transform = transform
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        indices = video_test_indices(len(record["paths"]), self.sequence_length)
        images = [self.transform(read_image(record["paths"][frame])) for frame in indices]
        metadata = {key: value for key, value in record.items() if key != "paths"}
        metadata["tracklet_length"] = len(record["paths"])
        metadata["sampled_frame_indices"] = indices
        # VCM exposes no parsed timestamps; retain all source names as temporal provenance.
        metadata["available_timestamps"] = [os.path.basename(path) for path in record["paths"]]
        metadata["timestamps"] = [os.path.basename(record["paths"][frame]) for frame in indices]
        return torch.cat(images, dim=0), metadata


def _identity_stratified(records, limit, per_modality=2):
    by_pid = {}
    for record in records:
        by_pid.setdefault(record["pid"], []).append(record)
    bundles = {}
    for pid, identity_records in by_pid.items():
        modalities = {modality: [] for modality in (0, 1)}
        for record in identity_records:
            modalities[record["modality"]].append(record)
        for values in modalities.values():
            values.sort(key=lambda value: value["tracklet_id"])
        # Skip incomplete identities: every selected identity has two tracklets per modality.
        if all(len(modalities[modality]) >= per_modality for modality in modalities):
            bundles[pid] = modalities

    if not bundles:
        raise RuntimeError("No training identity has {} tracklets in both modalities".format(per_modality))
    bundle_size = per_modality * 2
    if limit is not None and limit < bundle_size:
        raise ValueError("feature_limit must be at least {} to retain both modalities per identity".format(bundle_size))

    selected = []
    round_index = 0
    while True:
        progressed = False
        for pid in sorted(bundles):
            start = round_index * per_modality
            bundle = bundles[pid][0][start:start + per_modality] + bundles[pid][1][start:start + per_modality]
            if len(bundle) != bundle_size:
                continue
            if limit is not None and len(selected) + bundle_size > limit:
                return selected
            selected.extend(bundle)
            progressed = True
        if not progressed:
            return selected
        round_index += 1


def _collate(batch):
    frames, metadata = zip(*batch)
    return torch.stack(frames), list(metadata)


def validate_diagnostics(diagnostics, batch_size, sequence_length):
    expected = {
        "frame_cls": (batch_size, sequence_length, 768),
        "hyperbolic_temporal": (batch_size, sequence_length, 768),
        "hierarchical_memory": (batch_size, 6, sequence_length, 768),
        "retrieval_embedding": (batch_size, 1536),
    }
    for key, shape in expected.items():
        if key not in diagnostics or tuple(diagnostics[key].shape) != shape:
            actual = None if key not in diagnostics else tuple(diagnostics[key].shape)
            raise RuntimeError("Diagnostic {} has shape {}, expected {}".format(key, actual, shape))


def extract_training_features(model, samples, transform, sequence_length, device, output_dir,
                              batch_size=8, num_workers=0, limit=None):
    dataset = TrainingTrackletDataset(samples, transform, sequence_length, limit)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=_collate)
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for chunk_index, (frames, metadata) in enumerate(loader):
            batch_size_actual, channels, height, width = frames.shape
            frames = frames.to(device).view(batch_size_actual * sequence_length, channels // sequence_length, height, width)
            diagnostics = model.extract_diagnostics(frames)
            validate_diagnostics(diagnostics, batch_size_actual, sequence_length)
            arrays = {key: value.detach().cpu().numpy() for key, value in diagnostics.items()}
            prefix = os.path.join(output_dir, "chunk_{:06d}".format(chunk_index))
            np.savez_compressed(prefix + ".npz", **arrays)
            with open(prefix + ".json", "w", encoding="utf-8") as handle:
                json.dump(metadata, handle)
    return len(dataset)


def write_cache_manifest(output_dir, checkpoint_path, dataset, sequence_length, batch_size, feature_limit):
    """Bind benchmark chunks to one explicit training-only extraction run."""
    digest = hashlib.sha256()
    with open(checkpoint_path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    chunks = sorted(name for name in os.listdir(output_dir) if name.endswith(".npz"))
    manifest = {
        "format_version": "hha_diagnostic_cache_v2",
        "checkpoint_sha256": digest.hexdigest(),
        "dataset_split": "train",
        "sequence_length": sequence_length,
        "chunks": chunks,
        "extraction": {"dataset": dataset, "batch_size": batch_size, "feature_limit": feature_limit},
    }
    with open(os.path.join(output_dir, "cache_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
