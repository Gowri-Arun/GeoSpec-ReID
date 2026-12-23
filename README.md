# Hyperbolic Hierarchical Alignment for Video-Based Visible-Infrared Person Re-Identification

This repository provides the official implementation of **HHA: Hyperbolic Hierarchical Alignment for Video-Based Visible-Infrared Person Re-Identification**.

![HHA framework](assets/HHA.png)

---

## Getting Started

### Data Preparation

We provide training and evaluation code for **HITSZ-VCM** and **BUPTCampus**. Download and prepare each dataset following the instructions in its repository:

- [HITSZ-VCM](https://github.com/VCM-project233/MITML)
- [BUPTCampus](https://github.com/dyhBUPT/BUPTCampus)

In the commands below, replace `/path/to/HITSZ-VCM` and `/path/to/BUPTCampus` with the corresponding dataset root directories. Run all commands from the repository root.

### Training

Train HHA on **HITSZ-VCM**:

```bash
python main.py \
  --mode train --dataset vcm \
  --vcm_data_path /path/to/HITSZ-VCM \
  --output_path logs/vcm
```

Train HHA on **BUPTCampus**:

```bash
python main.py \
  --mode train --dataset bupt \
  --bupt_data_path /path/to/BUPTCampus \
  --output_path logs/bupt
```

### Pretrained Models

Pretrained HHA checkpoints for both datasets are available on [Google Drive](https://drive.google.com/drive/folders/16mCYjIoNLY0jc5RDYtIM3OPXaCrl8-FG?usp=sharing). Both models use a sequence length of 6 frames.

| Dataset | Checkpoint | Sequence Length |
| --- | --- | --- |
| HITSZ-VCM | `HHA_VCM.pth` | 6 |
| BUPTCampus | `HHA_BUPT.pth` | 6 |

Rename each downloaded checkpoint to `best_model.pth` and place it in the corresponding directory:

```text
checkpoints/
├── vcm/
│   └── best_model.pth    # HHA_VCM.pth
└── bupt/
    └── best_model.pth    # HHA_BUPT.pth
```

Set `--resume_test_path` to the directory containing `best_model.pth`.

### Evaluation

Evaluate the pretrained model on **HITSZ-VCM**:

```bash
python main.py \
  --mode test --dataset vcm \
  --vcm_data_path /path/to/HITSZ-VCM \
  --resume_test_path checkpoints/vcm \
  --output_path logs/vcm_test
```

Evaluate the pretrained model on **BUPTCampus**:

```bash
python main.py \
  --mode test --dataset bupt \
  --bupt_data_path /path/to/BUPTCampus \
  --resume_test_path checkpoints/bupt \
  --output_path logs/bupt_test
```

Evaluation reports Rank-1, Rank-5, Rank-10, Rank-20, and mAP for both infrared-to-visible and visible-to-infrared retrieval.

### Reproducible HITSZ-VCM Baseline

The baseline evaluator preserves HHA's six-frame sampling, raw dot-product similarity, camera filtering, and bidirectional transpose evaluation. It validates the official metadata split and strictly validates every checkpoint key and tensor shape before evaluation.

```bash
python evaluate_baseline.py \
  --dataset vcm --device cuda \
  --vcm_data_path /kaggle/input/hitsz-vcm/HITSZ-VCM \
  --resume_test_path /kaggle/input/hha-checkpoint/checkpoints/vcm \
  --output_path /kaggle/working/hha_eval \
  --report_path /kaggle/working/hha_eval/baseline_report.json
```

The report contains IR-to-RGB and RGB-to-IR Rank-1/mAP, elapsed evaluation time, and peak allocated VRAM. Required artifacts are the HITSZ-VCM root, `best_model.pth`, and OpenAI's ViT-B/16 CLIP file. HHA downloads CLIP to `~/.cache/clip` on first construction; enable Kaggle Internet or pre-populate that cache with the checksum-valid CLIP artifact.

Compatible environment: Python 3.9+, PyTorch 1.10+ with matching torchvision/CUDA, NumPy, Pillow, tqdm, `ftfy>=6.1`, and `regex`. Use the Kaggle image's CUDA-compatible Torch build; do not replace it with a CPU wheel.

Install the lightweight repository dependencies after selecting the correct Torch wheel:

```bash
python -m pip install -r requirements.txt
```

Kaggle setup: enable a T4 GPU and Internet, attach inputs named `hitsz-vcm` and `hha-checkpoint`, then run:

```bash
cp -a /kaggle/input/hha-modified-repository /kaggle/working/HHA
cd /kaggle/working/HHA
# Optional offline CLIP cache, if attached as /kaggle/input/clip-vit-b16/ViT-B-16.pt:
mkdir -p ~/.cache/clip && cp /kaggle/input/clip-vit-b16/ViT-B-16.pt ~/.cache/clip/
```

### Training-Only Diagnostic Extraction

This command never reads query/gallery tracklets. It deterministically round-robins training identities and writes one compressed `.npz` plus metadata `.json` per batch, so interrupted extraction retains prior chunks.

```bash
python extract_features.py \
  --dataset vcm --device cuda \
  --vcm_data_path /kaggle/input/hitsz-vcm/HITSZ-VCM \
  --resume_test_path /kaggle/input/hha-checkpoint/checkpoints/vcm \
  --feature_cache_dir /kaggle/working/hha_train_features \
  --feature_limit 1000 --feature_batch_size 8 --num_workers 2
```

Each chunk contains `frame_cls` `(B,6,768)`, final `hyperbolic_temporal` `(B,6,768)`, `hierarchical_memory` `(B,6,6,768)`, and the baseline `retrieval_embedding` `(B,1536)`. JSON metadata records PID, modality, camera, source tracklet ID, sampled frame indices, and source filenames (VCM exposes no separately parsed timestamps).

### Spectral Ablation on Cached Features

`extract_features.py --split test` caches the official query and gallery tracklets with the same model, transform, and frame sampling as the baseline evaluator. `run_spectral_ablation.py` then compares HHA with the arms in `configs/spectral_ablation.json` on CPU. It needs Python 3.10+ and the `geometry` package, exported from the pinned commit `d76fb31` rather than from the moving `research/geometry` branch. Extract the training cache without `--feature_limit`, using the same checkpoint and image size.

```bash
mkdir -p /kaggle/working/geometry_d76fb31
git archive d76fb31ce17eaaa0e0a216b1fffc73e34c733d28 geometry | tar -x -C /kaggle/working/geometry_d76fb31
python extract_features.py --split test --protocol official \
  --dataset vcm --device cuda \
  --vcm_data_path /kaggle/input/hitsz-vcm/HITSZ-VCM \
  --resume_test_path /kaggle/input/hha-checkpoint/checkpoints/vcm \
  --feature_cache_dir /kaggle/working/hha_test_official --feature_batch_size 32
PYTHONPATH=/kaggle/working/geometry_d76fb31 python run_spectral_ablation.py --protocol official \
  --train-cache /kaggle/working/hha_train_features \
  --test-cache /kaggle/working/hha_test_official \
  --baseline-report /kaggle/working/hha_eval/baseline_report.json \
  --output-dir /kaggle/working/ablation
```

The official protocol keeps HHA's 12-frame minimum and is the primary experiment. `--protocol extended` caches and reports all test tracklets separately; its numbers are not comparable with published HHA results. Manifests record the checkpoint, feature source, dataset metadata, preprocessing, sampling, protocol, and file hashes, and the runner rejects caches that differ or were modified. Fusion constants are chosen on training identities only. HHA was trained on those identities, so the chosen weights may favor HHA.

### CPU-Only GeoSpec-ReID Feasibility Benchmark

`geospec_benchmark.py` is a training-cache-only research feasibility benchmark. It does not load the model, train a backbone, access the official test split, or alter HHA. It evaluates original raw HHA dot products alongside matched origin-tangent/geodesic, sampling-aware, DC/non-DC, time-domain, mean-rate, and reversed-order controls using three fixed identity-disjoint development/validation splits. Fusion is selected only on development identities.

```bash
python geospec_benchmark.py \
  --cache-dir /path/to/hha_train_features \
  --output-dir geospec_results \
  --bootstrap-iterations 1000
python -m unittest tests.test_geospec_benchmark
```

Re-extract features into an empty directory before benchmarking: the extractor refuses a nonempty feature directory to prevent mixing runs. The benchmark requires `cache_manifest.json`, written by the current extractor, to verify the checkpoint SHA-256, training split, six-frame configuration, chunk list, array alignment, unique tracklet IDs, and finite values. By default, temporal spacing uses the cached sampled frame indices. The cache stores source filenames, not verified timestamps, and the benchmark never parses filenames as time. To use verified capture times, supply `--timestamp-sidecar /path/to/timestamps.json`, where the file maps each `tracklet_id` to six numeric nondecreasing timestamps. Zero-duration intervals are excluded rather than assigned an artificial duration.

Outputs are `results.csv`, `results.json`, `comparison_map.svg`, and `hypothesis_report.md`; JSON records CPU runtime and Python-allocation peak memory (`tracemalloc`), not process RSS. The report uses predefined GO/INCONCLUSIVE/NO-GO criteria and labels all outputs as training-cache feasibility evidence, never as official-test findings or confirmed novelty. Identity-disjoint cache tuning still cannot establish unseen-identity generalization because HHA may already have learned these training identities. Six frames provide only five temporal intervals; zero padding fixes descriptor length and does not create frequency resolution.

## Citation

If you find this work useful in your research, please cite our HHA paper and the related VLD work:

```bibtex
@inproceedings{li2026hha,
  title={Hyperbolic Hierarchical Alignment for Video-Based Visible-Infrared Person Re-Identification},
  author={Li, Shuang and Kuang, Changjiang and Leng, Jiaxu and Tan, Mingpi and Wu, Zhanjie and Yan, Shuanglin and Gao, Xinbo},
  booktitle={International Conference on Machine Learning},
  year={2026}
}

@article{li2025video,
  title={Video-Level Language-Driven Video-Based Visible-Infrared Person Re-Identification},
  author={Li, Shuang and Leng, Jiaxu and Kuang, Changjiang and Tan, Mingpi and Gao, Xinbo},
  journal={IEEE Transactions on Information Forensics and Security},
  year={2025},
  publisher={IEEE}
}
```
