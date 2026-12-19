<h1 align="center">ADAPT</h1>

<h2 align="center">Adaptive Hardness-Driven Dictionary Distillation for Incomplete Streaming View Clustering</h2>

<p align="center">
  Honglin Yuan · Yuan Sun · Xingfeng Li · Xi Wu · Xiaojian You · Zhenwen Ren
</p>
<p align="center">
  <strong>IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 2026</strong><br>
  Official PyTorch implementation
</p>
<p align="center">
  <a href="https://doi.org/10.1109/TPAMI.2026.3708904"><strong>Paper</strong></a> ·
  <a href="#results">Results</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#citation">Citation</a>
</p>

## 🔥 News

- **October 2026** · [ADAPT](https://doi.org/10.1109/TPAMI.2026.3708904) appears in *IEEE TPAMI*, volume 48, issue 10, pages 13424–13438.

## 📖 Introduction

### Motivation

When views arrive one at a time, the first view can shape the clusters so strongly that later views struggle to correct them. Missing samples make this dependence on arrival order worse. On ACM, simply changing the order of the same five views produces a wider spread in accuracy when samples are missing.

<p align="center">
  <img src="assets/view-order.png" width="740" alt="Four arrival orders for five ACM views and the resulting accuracy with complete and incomplete observations">
</p>

### Method

ADAPT learns a dictionary from the first complete view and uses it to teach each incoming view. The teacher changes as the stream progresses.

<p align="center">
  <a href="assets/framework.png"><img src="assets/framework.png" width="100%" alt="ADAPT framework showing teacher initialization, imputation, adaptive dictionary distillation, cluster guidance and teacher updates"></a>
</p>

1. **Initialize the teacher.** Learn a dictionary and sparse codes that capture the structure of the first view.
2. **Recover missing samples.** For each missing sample, use the teacher representation to find a similar observed sample in the incoming view.
3. **Adapt the distillation strength.** Estimate clustering quality in the teacher and student representations to adjust how much guidance the student receives.
4. **Update the teacher.** Use prototypes to guide clustering, then combine the teacher and student dictionaries and codes for the next view.

### Results

Clustering accuracy (ACC, %, mean ± standard deviation) reported in the [paper](https://doi.org/10.1109/TPAMI.2026.3708904) at four missing rates. On ALOI10, ADAPT reaches **94.16%** at a missing rate of 0.3 and **91.57%** at 0.7.

| Dataset | 0.1 | 0.3 | 0.5 | 0.7 |
|:---|---:|---:|---:|---:|
| Oxford4 | 36.35 ± 1.34 | 35.27 ± 2.43 | 34.30 ± 1.64 | 34.28 ± 1.31 |
| ALOI10 | 91.34 ± 5.26 | 94.16 ± 0.67 | 89.84 ± 4.87 | 91.57 ± 1.19 |
| LandUse21 | 28.13 ± 0.57 | 26.83 ± 0.82 | 25.78 ± 0.41 | 24.60 ± 0.40 |
| NUS | 23.08 ± 0.49 | 22.20 ± 0.72 | 21.32 ± 1.17 | 20.41 ± 1.16 |
| ACM | 64.03 ± 0.34 | 61.64 ± 0.44 | 59.91 ± 0.86 | 57.70 ± 1.32 |
| ALOI-deep | 89.30 ± 1.37 | 87.19 ± 1.18 | 85.83 ± 1.18 | 84.81 ± 2.32 |
| YTF10 | 76.06 ± 4.28 | 76.78 ± 0.99 | 75.09 ± 6.78 | 73.60 ± 5.24 |
| YTF20 | 71.30 ± 3.08 | 68.94 ± 3.67 | 67.95 ± 2.91 | 64.77 ± 1.98 |

## Datasets

You can find the multi-view dataset collection from [PMIMC](https://github.com/hl-yuan/PMIMC) on [Quark](https://pan.quark.cn/s/8d8c394501f7). It covers only part of the ADAPT benchmarks. Check the file names and sample counts below before training.

- **Quick start.** Download [ALOI_10.mat](https://github.com/hl-yuan/DSVC/blob/main/Datasets/ALOI_10.mat) and save it as `Datasets/ALOI_10.mat` in the repository root. [LandUse_21.mat](https://github.com/hl-yuan/DSVC/blob/main/Datasets/LandUse_21.mat) is also available in the DSVC repository.
- **Other benchmarks.** The [DSVC collection on Quark](https://pan.quark.cn/s/2d12ce7c83c0) lists Oxford4, NUS, ACM and YTF10 under `DATASET/MultiViewDataSet/`. Place the extracted files in `Datasets/`, alongside `code/`.
- **Version check.** The public collections do not list a confirmed copy of `Aloideep3v.mat` or the YTF20 version used here. For YTF20, check that `X` is a 4 × 1 cell array with 63,896 samples per view. A matching file name alone does not identify the feature set.

| Dataset | File | Samples | Views | Classes |
|:---|:---|---:|---:|---:|
| Oxford4 | `oxford4.mat` | 800 | 3 | 4 |
| ALOI10 | `ALOI_10.mat` | 1,079 | 4 | 10 |
| LandUse21 | `LandUse_21.mat` | 2,100 | 3 | 21 |
| NUS | `NUS.mat` | 2,400 | 6 | 12 |
| ACM | `ACM.mat` | 3,025 | 5 | 3 |
| ALOI-deep | `Aloideep3v.mat` | 10,800 | 3 | 100 |
| YTF10 | `YTF10.mat` | 38,654 | 4 | 10 |
| YTF20 | `YTF20.mat` | 63,896 | 4 | 20 |

Each file contains `X`, a cell array of feature matrices with one row per sample, and `Y`, the class labels used for evaluation. [data_loader.py](code/data_loader.py) scales each view and generates missingness masks.

## ⚙️ Training

### Quick start

Use a Python environment with an NVIDIA GPU and a [CUDA-enabled build of PyTorch](https://pytorch.org/get-started/locally/). The paper used PyTorch 2.3.0 on Linux with a 24 GB RTX 4090.

```bash
git clone https://github.com/hl-yuan/ADAPT.git
cd ADAPT
python -m pip install -r requirements.txt
```

After placing `ALOI_10.mat` in `Datasets/`, run one experiment from the repository root.

```bash
python code/run_one.py ALOI_10 --missing-rate 0.3 --seed 1 --dictionary-size 64
```

For a short installation check, add `--teacher-epochs 1 --student-epochs 1`. The script prints ACC, NMI, F-measure, ARI, recall, precision and purity after the last view. Use the file name without `.mat` to select another dataset.

### Full experiment

The original [main.py](code/main.py) loops over all eight datasets, ten missing rates (0.0 to 0.9 in steps of 0.1) and five seeds (1–5). Run it from `code/` so that its relative data path resolves to `../Datasets/`.

```bash
cd code
python main.py
```

### Main settings

| Parameter | Paper | Default in the released code |
|:---|:---|:---|
| Optimizer and learning rate | Adam, 0.00001 | Adam, 0.00001 |
| Batch size | 256 | 256 |
| Feature dimension | 256 | 256 |
| Teacher / student epochs | 200 / 100 | 200 / 100 |
| Dictionary size | 64 | 128 |
| Distillation weight | 0.1 for ALOI-deep, ACM and YTF20, 1 elsewhere | Dataset-specific `beta1` in [data_loader.py](code/data_loader.py) |

To use the paper settings for a single run, pass `--dictionary-size 64` and the corresponding `--beta1` value to [run_one.py](code/run_one.py).

## Citation

If you use ADAPT in your research, please cite our paper.

```bibtex
@article{yuan2026adapt,
  title   = {Adaptive Hardness-Driven Dictionary Distillation for Incomplete Streaming View Clustering},
  author  = {Yuan, Honglin and Sun, Yuan and Li, Xingfeng and Wu, Xi and You, Xiaojian and Ren, Zhenwen},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026},
  volume  = {48},
  number  = {10},
  pages   = {13424--13438},
  doi     = {10.1109/TPAMI.2026.3708904}
}
```
