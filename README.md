<div align="center">

# <img src="images/spanvla_logo.png" width="35" height="35" style="vertical-align: middle; margin-right: 10px;"> SpanVLA 

[![website](https://img.shields.io/badge/Website-Explore%20Now-blueviolet?style=flat&logo=google-chrome)](https://spanvla.github.io/)
[![paper](https://img.shields.io/badge/arXiv-2604.19710-B31B1B.svg?style=flat&logo=arxiv)](https://arxiv.org/abs/2604.19710)
[![dataset](https://img.shields.io/badge/Dataset-Coming_Soon-gre.svg?style=flat&logo=huggingface)](#release-plan)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](LICENSE)

</div>

[ICLR 2027] This is the official implementation of the paper:

**SpanVLA: Learning from Negative-Recovery Samples with Fast Action Bridging for Vision-Language-Action Model**

[Zewei Zhou](https://zewei-zhou.github.io/)<sup>1,2*</sup>, [Ruining Yang](https://scholar.google.com/citations?user=qDBpexUAAAAJ&hl=en)<sup>2,3*</sup>, [Xuewei (Tony) Qi](https://scholar.google.com/citations?hl=en&user=pOA6uKMAAAAJ&view_op=list_works&sortby=pubdate)<sup>2†</sup>, [Yiluan Guo](https://scholar.google.com/citations?user=iQx57VIAAAAJ&hl=en)<sup>2</sup>, [Sherry X. Chen](https://sherryxtchen.github.io/)<sup>2</sup>, [Tao Feng](https://openreview.net/profile?id=~Tao_Feng17)<sup>2</sup>, [Kateryna Pistunova](https://scholar.google.com/citations?user=V7QY5j0AAAAJ&view_op=list_works&sortby=pubdate)<sup>2</sup>, [Yishan Shen](https://scholar.google.com/citations?user=Is58Ix8AAAAJ&hl=en/)<sup>2</sup>, [Walter Zimmer](https://openreview.net/profile?id=~Walter_Zimmer1)<sup>1</sup>, [Lili Su](https://lilisu3.sites.northeastern.edu/)<sup>3</sup>, [Jiaqi Ma](https://mobility-lab.seas.ucla.edu/about/)<sup>1</sup>

<sup>1</sup> University of California, Los Angeles, USA | <sup>2</sup> Motional, USA  | <sup>3</sup> Northeastern University, USA

<sup>*</sup> Equal contribution. <sup>†</sup> Corresponding author.

![teaser](images/spanvla_teaser.svg)


SpanVLA combines an efficient action bridge using sparse KV caches and history initialization with learning from negative-recovery samples to improve planning robustness and performance.

## News
- **2026/12** : SpanVLA is accepted by [ICLR 2027](https://iclr.cc/) 👏👏.
- **2026/12** : [SpanVLA checkpoints](https://huggingface.co/Zewei-Zhou/SpanVLA) are now released.
- **2026/12** : SpanVLA codebase is now released.
- **2026/04** : [SpanVLA](https://arxiv.org/abs/2604.19710v1) posted on arXiv.

## Release Plan

- ✅  SpanVLA paper and [project page](https://spanvla.github.io/)
- ✅  SpanVLA training and evaluation code
- ✅  SpanVLA checkpoints
- [ ] nuReasoning-NR data and benchmark

## Devkit Setup

### 1. Environment

The [installer](scripts/install.sh) sets up Python 3.9, PyTorch 2.4.0 with CUDA 12.1, and the bundled NAVSIM v1 devkit. 

```bash
git clone https://github.com/motional/SpanVLA.git
cd SpanVLA
bash scripts/install.sh --system
```

Set `OPENSCENE_DATA_ROOT` in the generated `env.sh`. From the repository root, run the following in each new shell.

```bash
conda activate spanvla
source env.sh
```

### 2. Dataset Downloading

**For evaluation**, download NavTest logs, camera images, maps, and the synthetic scenes for NavHard. Use `--split navtest` to skip NavHard.

```bash
python -m tools.download.data --output "$OPENSCENE_DATA_ROOT" --split all
```

**For training**, follow the [NAVSIM dataset instructions](https://github.com/autonomousvision/navsim/blob/v2.0/docs/install.md) to download the NavTrain logs, camera images, and maps. The loader expects the following layout.

```text
$OPENSCENE_DATA_ROOT/
├── maps/
├── navsim_logs/
│   ├── trainval/
│   └── test/
├── sensor_blobs/
│   ├── trainval/
│   └── test/
└── navhard_two_stage/
    ├── sensor_blobs/
    └── synthetic_scene_pickles/
```

### 3. NavHard Setup (optional)

The [setup script](scripts/setup_navhard.sh) installs NAVSIM v2 at `$NAVSIM_V2_ROOT` for NavHard evaluation.

```bash
bash scripts/setup_navhard.sh
```

### 4. Pretrained Models

**For training**, download the Qwen backbone and processor. The repository already includes the [action codebook](codebook_cache/agent_vocab.pkl).

```bash
python -m tools.download.checkpoints --qwen-only
```

**For evaluation**, download Qwen and both [SpanVLA checkpoints](https://huggingface.co/Zewei-Zhou/SpanVLA). If the repository requires authentication, run `huggingface-cli login` with an account that has access.

```bash
python -m tools.download.checkpoints --qwen --output "$SPANVLA_CKPT_ROOT"
```

| Benchmark | Checkpoint in `$SPANVLA_CKPT_ROOT` | Download only this model |
| --- | --- | --- |
| NavTest (NAVSIM v1) | `spanvla_navtest.ckpt` | `--model navtest` |
| NavHard (NAVSIM v2) | `spanvla_navhard.ckpt` | `--model navhard` |

To evaluate your own Bridge model, pass `--checkpoint /path/to/model.ckpt` to either evaluation script.

## Getting Started

To evaluate a trained model, go directly to [Evaluation](#5-evaluation). For training, follow steps 1–4. The training scripts default to eight GPUs. Pass `--devices 1` for a single GPU and adjust the batch size in the corresponding [training configuration](config/training/) to fit available memory.

### 1. Dataset Preprocessing

Export one JSON file per NavTrain scene and build the metric cache for reinforcement learning.

```bash
python -m tools.preprocessing.nuplan --split navtrain \
  --logs "$OPENSCENE_DATA_ROOT/navsim_logs/trainval" \
  --sensors "$SPANVLA_SENSOR_ROOT/trainval" \
  --output "$SPANVLA_JSON_ROOT/navtrain" --workers 8

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SPLIT=navtrain bash scripts/cache_metrics.sh
```

Move a held-out subset of the exported files from `$SPANVLA_JSON_ROOT/navtrain` to `$SPANVLA_JSON_ROOT/navval`. Split by `log_name` to keep neighboring frames from the same drive together.

### 2. Supervised Fine-Tuning (SFT)

[Configure SFT](config/training/sft.yaml) here. The vision encoder stays frozen.

```bash
bash scripts/run_sft.sh
```

Set `SFT_CHECKPOINT` in `env.sh` to a checkpoint from `exp/sft/checkpoints/`.

### 3. Reinforcement Fine-Tuning (RFT)

[Configure RFT](config/training/rft.yaml) here.

```bash
bash scripts/run_rft.sh
```

Set `RFT_CHECKPOINT` in `env.sh` to a checkpoint from `exp/rft/checkpoints/`.

### 4. Efficient Action Bridge Training

[Bridge training](config/training/bridge.yaml) merges the LoRA weights into the backbone, freezes the vision-language model, and trains the continuous action head on ground-truth trajectories.

```bash
bash scripts/run_bridge.sh
```

The trainer saves checkpoints under `exp/bridge/checkpoints/` and ranks them by validation average displacement error (ADE).

### 5. Evaluation

Both benchmarks use [the same inference configuration](config/eval/spanvla.yaml). Run preprocessing and caching once per split. The examples use eight CPU workers for caching.

#### NavTest · NAVSIM v1

```bash
python -m tools.preprocessing.nuplan --split navtest \
  --logs "$OPENSCENE_DATA_ROOT/navsim_logs/test" \
  --sensors "$SPANVLA_SENSOR_ROOT/test" \
  --output "$SPANVLA_JSON_ROOT/navtest" --workers 8

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SPLIT=navtest WORKER=ray_distributed bash scripts/cache_metrics.sh worker.threads_per_node=8

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
bash scripts/eval_navtest.sh
```

NavTest writes per-scene trajectories and PDMS scores to `exp/navtest.csv`.

#### NavHard · NAVSIM v2

```bash
PYTHONPATH="$NAVSIM_V2_ROOT:$SPANVLA_ROOT" python -m tools.preprocessing.navhard \
  --out-root "$SPANVLA_JSON_ROOT/navhard" --workers 8

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SPLIT=navhard_two_stage WORKER=ray_distributed bash scripts/cache_metrics.sh worker.threads_per_node=8

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
bash scripts/eval_navhard.sh
```

NavHard saves two-stage EPDMS results to `exp/navhard/summary.csv` and per-scene scores to `exp/navhard/scores.csv`.

## Results

Single-trajectory results on a 0–100 scale, as reported on the [project page](https://spanvla.github.io/#results).

| Benchmark | Metric | SpanVLA |
| --- | --- | ---: |
| NavTest (NAVSIM v1) | PDMS ↑ | **90.8** |
| NavHard (NAVSIM v2) | Two-stage EPDMS ↑ | **40.8** |

## Acknowledgements

Qian Zhu, Haram Kim, and Baoshu Qi prepared and annotated nuReasoning-NR. Muhammad Taufik Tirtosudiro and Jiong Yang helped build the evaluation pipeline. We thank Nitin Kapania, Sourabh Vora, and Balajee Kannan for supporting the project, along with the Amazon AI PhD Fellowship and Qualcomm Innovation Fellowship.

SpanVLA builds on [AutoVLA](https://github.com/ucla-mobility/AutoVLA), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), and [NAVSIM](https://github.com/autonomousvision/navsim). See the [Apache 2.0 license](LICENSE).

## Citation

If you find this repository useful for your research, please consider giving us a star 🌟 and citing our paper.

```bibtex
@article{zhou2026spanvla,
  title   = {{SpanVLA}: Learning from Negative-Recovery Samples with Fast Action Bridging for Vision-Language-Action Model},
  author  = {Zhou, Zewei and Yang, Ruining and Qi, Xuewei and Guo, Yiluan and Chen, Sherry X. and Feng, Tao and Pistunova, Kateryna and Shen, Yishan and Zimmer, Walter and Su, Lili and Ma, Jiaqi},
  journal = {arXiv preprint arXiv:2604.19710},
  year    = {2026}
}
```
