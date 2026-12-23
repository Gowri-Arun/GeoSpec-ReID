import json
import os
import time

import torch

from core import Base, test_vcm
from data_loader.loader import Loader
from main import build_parser, seed_torch


def main(config):
    if config.dataset != "vcm":
        raise RuntimeError("This baseline reporter is intentionally limited to HITSZ-VCM")
    seed_torch(config.seed)
    loaders = Loader(config)
    base = Base(config)
    base.resume_model(config.resume_test_path)

    if base.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(base.device)
        torch.cuda.synchronize(base.device)
    started = time.perf_counter()
    cmc_ir_rgb, map_ir_rgb, cmc_rgb_ir, map_rgb_ir, text_ir_rgb, text_rgb_ir = test_vcm(base, loaders)
    if base.device.type == "cuda":
        torch.cuda.synchronize(base.device)
        peak_vram_mb = torch.cuda.max_memory_allocated(base.device) / (1024 ** 2)
    else:
        peak_vram_mb = 0.0

    report = {
        "checkpoint": os.path.join(config.resume_test_path, "best_model.pth"),
        "device": str(base.device),
        "runtime_seconds": time.perf_counter() - started,
        "peak_vram_mb": peak_vram_mb,
        "ir_to_rgb": {"rank1": float(cmc_ir_rgb[0]), "mAP": float(map_ir_rgb)},
        "rgb_to_ir": {"rank1": float(cmc_rgb_ir[0]), "mAP": float(map_rgb_ir)},
    }
    print(text_ir_rgb)
    print(text_rgb_ir)
    print(json.dumps(report, indent=2))
    report_path = config.report_path or os.path.join(config.output_path, "baseline_report.json")
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument("--report_path", default=None)
    args = parser.parse_args()
    main(args)
