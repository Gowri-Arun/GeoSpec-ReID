import argparse

from core import Base
from data_loader.loader import Loader
from main import build_parser, seed_torch
from tools.feature_extraction import extract_training_features


def main(config):
    if config.dataset != "vcm":
        raise RuntimeError("Training feature extraction is currently implemented only for HITSZ-VCM")
    seed_torch(config.seed)
    loaders = Loader(config)
    base = Base(config)
    base.resume_model(config.resume_test_path)
    count = extract_training_features(
        base.model, loaders.samples, loaders.transform_test, config.sequence_length, base.device,
        config.feature_cache_dir, batch_size=config.feature_batch_size, num_workers=config.num_workers,
        limit=config.feature_limit,
    )
    print("Wrote diagnostic feature chunks for {} training tracklets to {}".format(count, config.feature_cache_dir))


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument("--feature_cache_dir", required=True)
    parser.add_argument("--feature_limit", type=int, default=None)
    parser.add_argument("--feature_batch_size", type=int, default=8)
    args = parser.parse_args()
    main(args)
