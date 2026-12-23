import inspect
import os

import torch
import torchvision

from core import Base
from data_loader.loader import Loader
from data_loader.vcm_data_manager import VCM
from main import build_parser, seed_torch
from tools.feature_cache import PROTOCOL_MIN_LENGTH, feature_compatibility, sha256_file
from tools.feature_extraction import (
    QueryGalleryTrackletDataset, TrainingTrackletDataset, extract_features, write_cache_manifest,
)


def _samples(config, loaders):
    """Official keeps the loader's own samples; extended re-reads VCM metadata without the length filter."""
    official = inspect.signature(VCM.__init__).parameters["min_seq_len"].default
    if official != PROTOCOL_MIN_LENGTH["official"]:
        raise RuntimeError("HHA's minimum tracklet length changed; the official protocol no longer matches")
    if config.protocol == "official":
        return loaders.samples
    return VCM(config, min_seq_len=PROTOCOL_MIN_LENGTH[config.protocol])


def main(config):
    if config.dataset != "vcm":
        raise RuntimeError("Feature extraction is currently implemented only for HITSZ-VCM")
    if config.split == "train" and config.protocol != "official":
        raise RuntimeError("The extended protocol applies to the test split only")
    if config.split == "test" and config.feature_limit is not None:
        raise RuntimeError("feature_limit would silently change the test protocol")
    if os.path.isdir(config.feature_cache_dir) and any(name.endswith((".npz", ".json")) for name in os.listdir(config.feature_cache_dir)):
        raise RuntimeError("feature_cache_dir must be empty to prevent mixing extraction runs")
    seed_torch(config.seed)
    loaders = Loader(config)
    base = Base(config)
    base.resume_model(config.resume_test_path)
    samples = _samples(config, loaders)
    if config.split == "train":
        dataset = TrainingTrackletDataset(samples, loaders.transform_test, config.sequence_length, config.feature_limit)
    else:
        dataset = QueryGalleryTrackletDataset(samples, loaders.transform_test, config.sequence_length)
    compatibility = feature_compatibility(
        sha256_file(os.path.join(config.resume_test_path, "best_model.pth")), config.vcm_data_path,
        config.sequence_length, config.img_h, config.img_w, loaders.transform_test,
    )
    count = extract_features(base.model, dataset, base.device, config.feature_cache_dir,
                             batch_size=config.feature_batch_size, num_workers=config.num_workers)
    write_cache_manifest(config.feature_cache_dir, config.split, config.protocol, count, compatibility, {
        "dataset": config.dataset, "batch_size": config.feature_batch_size, "feature_limit": config.feature_limit,
        "seed": config.seed, "device": str(base.device), "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    })
    print("Wrote diagnostic feature chunks for {} {} tracklets ({} protocol) to {}".format(
        count, config.split, config.protocol, config.feature_cache_dir))


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument("--feature_cache_dir", required=True)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--protocol", choices=tuple(PROTOCOL_MIN_LENGTH), default="official",
                        help="official: HHA's 12-frame minimum; extended: all test tracklets, not comparable with HHA")
    parser.add_argument("--feature_limit", type=int, default=None)
    parser.add_argument("--feature_batch_size", type=int, default=8)
    args = parser.parse_args()
    main(args)
