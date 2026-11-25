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
