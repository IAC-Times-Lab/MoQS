<div align="center">

# MoQS: Mixture of Quantile-Shape Experts for Multivariate Probabilistic Time Series Forecasting

**Official PyTorch implementation**

[Paper](#citation) | [Getting Started](#getting-started) | [Reproducing the Paper](#reproducing-the-paper) | [Baselines](#baselines) | [Citation](#citation)

</div>

---

## Overview

Multivariate probabilistic forecasting requires a conditional distribution for every target variable at every
forecast step, and these distributions differ in width, skewness and tails as well as in location. Existing
forecasters produce all of them with a single prediction head.

**MoQS** models location and shape separately:

- **Median-anchored quantile-shape experts.** A shared median head fixes the location. Each of the *K* experts
  outputs a monotone quantile shape that vanishes at the median, and a sparse gate convexly combines *A* of them
  for each target variable and forecast step. The combined quantiles never cross and the median is preserved.
- **Distribution-aware encoder.** Within-patch quantile statistics and the Gaussian mixture components of the
  within-window residuals give the gate distributional information about the history.
- **Future-state supervision.** A training-only branch that shares parameters with the history encoder encodes the
  ground-truth future and supervises the latent states on which the gate relies.

<p align="center">
  <a href="MoQS/fig/MoQS.pdf">
    <img src="MoQS/fig/MoQS.png" width="95%" alt="Overall architecture of MoQS">
  </a>
</p>

## Main Results

| Setting | Result |
| --- | --- |
| 10 long-term benchmarks, 14 methods | best in 14 of 20 dataset–metric pairs; CRPS −3.5% on average over the strongest per-dataset baseline |
| 8 short-term benchmarks, 14 methods | best in 12 of 16 dataset–metric pairs; CRPS −4.6% on average over the strongest per-dataset baseline |
| Plug-in on 6 backbones | CRPS −4.2% to −6.7% over a shared quantile head (parameter-matched single expert: −0.9% to −2.3%) |
| Synthetic data with known quantiles | NMI 0.71 between the gate's preferred expert and the true distribution family |

Full tables are given in the paper.

## Repository Structure

```
MoQS/
├── run.py                        # training and evaluation entry point
├── predict.py                    # inference from a checkpoint
├── moqs/
│   ├── model.py                  # MoQS: encoder, future latent states, median head, quantile-shape experts, gate
│   ├── modules/                  # building blocks of the model
│   │   ├── distribution_features.py  # within-patch quantile statistics
│   │   ├── pattern_mixture.py        # residual mixture memory
│   │   ├── temporal_context.py       # multi-scale depthwise convolution
│   │   ├── channel_groups.py         # channel-group attention
│   │   ├── future_state.py           # reference branch and future-state supervision
│   │   ├── expert_routing.py         # top-A gate, dense and sparse dispatch
│   │   ├── research_layers.py        # prediction heads and shared layers
│   │   └── probabilistic_aux.py      # auxiliary objectives
│   ├── losses/                   # quantile loss, future-state supervision, regularization, expert objectives
│   ├── data/                     # chronological splits, window loaders, synthetic series with known quantiles
│   └── utils/                    # quantile grids, metrics, routing diagnostics, cost accounting
├── baselines/
│   ├── adapters/                 # one adapter per baseline: same split, normalization, quantile levels, metrics
│   └── official/                 # official baseline code at pinned commits
├── scripts/                      # data preparation and experiment runners
└── tests/
```

## Getting Started

### 1. Environment

Install PyTorch (≥ 2.1) for your platform and CUDA version following the official instructions at
[pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/)
(older releases: [pytorch.org/get-started/previous-versions](https://pytorch.org/get-started/previous-versions/)), then the remaining dependencies:

```bash
conda create -n moqs python=3.10 -y
conda activate moqs
pip install torch --index-url https://download.pytorch.org/whl/cu121   # example for CUDA 12.1; CPU only: .../whl/cpu
pip install -r requirements.txt
pip install -r requirements-baselines.txt                              # only needed for the baselines
```

Tested with Python 3.10 and PyTorch ≥ 2.1.

### 2. Data

Place all datasets under `./dataset` (or set `DATA_ROOT`).

| Dataset | Source | Path |
| --- | --- | --- |
| ETTh1, ETTh2, ETTm1, ETTm2 | [ETDataset](https://github.com/zhouhaoyi/ETDataset) | `dataset/ETT-small/` |
| Weather, Electricity, Traffic, Exchange, ILI | [Time-Series-Library](https://github.com/thuml/Time-Series-Library) | `dataset/<name>/` |
| Solar (long-term) | `solar_AL.txt` from [multivariate-time-series-data](https://github.com/laiguokun/multivariate-time-series-data) | `dataset/solar/solar.csv` |
| Electricity, Solar, Traffic, Exchange (short-term) | [GluonTS](https://github.com/awslabs/gluonts) datasets, split as in [ProbTS](https://github.com/microsoft/ProbTS) | `dataset/gluonts/` |

```bash
python scripts/prepare_solar.py /path/to/solar_AL.txt --out dataset/solar/solar.csv
pip install gluonts && python scripts/prepare_gluonts.py --out-dir dataset/gluonts
```

Expected layout:

```
dataset/
├── ETT-small/{ETTh1,ETTh2,ETTm1,ETTm2}.csv
├── weather/weather.csv
├── electricity/electricity.csv
├── traffic/traffic.csv
├── exchange_rate/exchange_rate.csv
├── illness/national_illness.csv
├── solar/solar.csv
└── gluonts/{electricity,solar,traffic,exchange_rate}_nips.csv (+ .split.json)
```

### 3. Train and evaluate

```bash
python run.py --csv dataset/ETT-small/ETTh1.csv --split ett-hour --context 96 --horizon 96 \
  --moe-site decoder --routing task --experts 16 --active 4 --dim 128 --heads 4 \
  --patch 8 --stride 8 --group-size 16 --local-norm --quantiles main17 \
  --batch-size 4 --lr 1e-3 --epochs 20 --patience 8 --seed 42 --out runs/etth1_h96
```

The same run through the preset scripts:

```bash
VARIANTS=dec_task SEEDS=42 HORIZONS=96 bash scripts/run_dataset.sh ETTh1 runs/etth1
```

Each run directory contains

| File | Content |
| --- | --- |
| `metrics.json` | CRPS, NMAE, PICP, MPIW, IS and QCE on the raw scale, per target and averaged |
| `test_predictions.npz` | `predictions` [N, H, C, J], `targets` [N, H, C], `quantiles`, `origins` |
| `training.log` | training and validation log |
| checkpoint | best model selected on the validation set |

## Reproducing the Paper

### Protocols

| | Long-term | Short-term |
| --- | --- | --- |
| Datasets | ETTh1/h2/m1/m2, Weather, Electricity, Traffic, Exchange, ILI, Solar | ETTh1/h2/m1/m2, Electricity, Solar, Traffic, Exchange |
| Lookback L | 96 (ILI: 36) | 24 (Exchange: 30) |
| Horizon H | 96, 192, 336, 720 (ILI: 24, 36, 48, 60) | 24 (Exchange: 30) |
| Split | ETT 12/4/4 months; others 7:1:2 | ETT as long-term; others GluonTS rolling windows |

### Hyperparameters

All datasets share one configuration.

| Hyperparameter | Value |
| --- | --- |
| Model width *d* / attention heads | 128 / 4 |
| Patch length / stride | 8 / 8 |
| Experts *K* / active experts *A* | 16 / 4 |
| Expert hidden width | 2*d* |
| Step group size $H_g$ | 16 |
| Channel group width $w_g$ / stride | 4 / 2 |
| Depthwise-convolution kernel sizes $\Omega$ | {3, 5, 9} |
| Quantile levels | 17 (0.01, 0.05, 0.10, …, 0.90, 0.95, 0.99) |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4, batch size 4 |
| Epochs / patience | 20 / 8 validations |
| Seeds | 42, 2021, 2022, 2023, 2024 |

### All experiments

```bash
# Stage 1: long-term comparison, plug-in experiment, synthetic data
STAGE=1 GPUS_MAIN="0 1 2" GPUS_PLUGIN="3" GPUS_SYN="3" bash scripts/run_paper.sh runs/paper
# Stage 2: head/supervision ablation, encoder ablation, short-term comparison
STAGE=2 GPUS_ABL="0" GPUS_ENC="1" GPUS_SHORT="2 3" bash scripts/run_paper.sh runs/paper
# Stage 3: remaining seeds, K x A sweep, efficiency
STAGE=3 GPUS_MAIN="0 1" GPUS_SWEEP="2" GPU_EFF="3" bash scripts/run_paper.sh runs/paper
```

`RESUME=1` continues interrupted runs; `DRY_RUN=1` writes the job plans only.
A single experiment group can be run on several GPUs with

```bash
GPUS="0 1 2 3" JOBS_PER_GPU=6 DATASETS="ETTh1 weather electricity solar" GROUP=ablation \
  bash scripts/run_benchmark.sh runs/ablation
```

| `GROUP` | Variants |
| --- | --- |
| `main` | `dec_task` (MoQS) and the 14 baselines `base_<name>` |
| `ablation` | `shared` (shared quantile head), `seg_prompt` (segment-wise heads), `dec_task_k1_a1` (single expert), `dec_task_k1_a1_e32` (parameter-matched single expert), `dec_token` (gate without query vectors), `dec_shared` (task-agnostic gate), `dec_uniform` (equal-weight average of all K experts, no gate), `dec_task_nofss` (no future-state supervision) |
| `encoder` | `dec_task_nodf` (no patch statistics), `dec_task_nopm` (no residual mixture memory), `dec_task_nodist` (neither), `dec_task_noms` (no multi-scale convolution), `dec_task_chfull` (full channel attention) |
| `sweep` | `dec_task_k<K>_a<A>`, K ∈ {4, 8, 16, 32}, A ∈ {1, 2, 4} |
| `plugin` | `plug_<backbone>_{qh,qe1,qe}` on PatchTST, iTransformer, DLinear, DUET, TFPS, LatentTSF |
| `synthetic` | `dec_task`, `dec_task_k1_a1`, `dec_task_k1_a1_e32`, `shared`, `seg_prompt` |

Synthetic experiment and efficiency measurement:

```bash
GPUS="0 1" bash scripts/run_synthetic_parallel.sh runs/synthetic     # Q-MAE (column qerr), NMI, purity
python scripts/measure_efficiency.py --datasets electricity traffic --horizons 96 --out runs/efficiency.csv
```

## Baselines

The 14 baselines run from their official code in `baselines/official/` (unmodified, pinned commits below) through thin
adapters in `baselines/adapters/` that share our data split, normalization, quantile levels and metrics. Point
forecasters are equipped with the shared quantile head (+QH). `baselines/official/fetch.sh` re-creates the
copies from the pinned commits.

| Method | Group | Official code | Commit |
| --- | --- | --- | --- |
| Any-quantile | Quantile / step-wise distribution | [boreshkinai/any-quantile](https://github.com/boreshkinai/any-quantile) | `d2840c0` |
| interPDN | Quantile / step-wise distribution | [leonardokong486/interPDN](https://github.com/leonardokong486/interPDN) | `7918983` |
| DLN-SQR | Quantile / step-wise distribution | [Coopez/CDF-Forecasts-with-DLNs](https://github.com/Coopez/CDF-Forecasts-with-DLNs) | `fa88953` |
| MMPD | Generative | [Thinklab-SJTU/MMPD](https://github.com/Thinklab-SJTU/MMPD) | `8e42bfe` |
| K²VAE | Generative | [decisionintelligence/K2VAE](https://github.com/decisionintelligence/K2VAE) | `19c602a` |
| TimePrism | Generative | [Fifthky/TimePrism](https://github.com/Fifthky/TimePrism) | `dc386a8` |
| PPM | Generative | [ljl8336/PPM](https://github.com/ljl8336/PPM) | `6b4206a` |
| DiffPTS | Generative | [wwy155/DiffPTS](https://github.com/wwy155/DiffPTS) | `e9a7d1d` |
| Dynamic TMoE | Mixture of experts (+QH) | [andone-07/Dynamic-TMoE](https://github.com/andone-07/Dynamic-TMoE) | `3e41235` |
| TFPS | Mixture of experts (+QH) | [syrGitHub/TFPS](https://github.com/syrGitHub/TFPS) | `83a1182` |
| DUET | Mixture of experts (+QH) | [decisionintelligence/DUET](https://github.com/decisionintelligence/DUET) | `dcc6e67` |
| Time-MoE | Mixture of experts (+QH) | [Time-MoE/Time-MoE](https://github.com/Time-MoE/Time-MoE) | `915bfda` |
| TimeAlign | Future-representation supervision (+QH) | [TROUBADOUR000/TimeAlign](https://github.com/TROUBADOUR000/TimeAlign) | `ab2dff5` |
| LatentTSF | Future-representation supervision (+QH) | [Muyiiiii/LatentTSF](https://github.com/Muyiiiii/LatentTSF) | `7c8ae94` |

```bash
python -m baselines.smoke                                    # smoke test of all adapters
GROUP=baselines bash scripts/run_dataset.sh ETTh1 runs/baselines_etth1
```

Time-MoE loads [TimeMoE-50M](https://huggingface.co/Maple728/TimeMoE-50M); on an offline machine pass
`--baseline-args '{"model_path": "/path/to/TimeMoE-50M"}'`.

## Tests

```bash
python -m pytest -q tests
```

## Citation

If you find this repository useful, please cite our paper:

```bibtex
@article{moqs,
  title   = {MoQS: Mixture of Quantile-Shape Experts for Multivariate Probabilistic Time Series Forecasting},
  author  = {},
  journal = {Knowledge-Based Systems},
  year    = {}
}
```

## Acknowledgement

We thank the authors of the following repositories for their datasets, protocols and code:
[ProbTS](https://github.com/microsoft/ProbTS),
[Time-Series-Library](https://github.com/thuml/Time-Series-Library),
[ETDataset](https://github.com/zhouhaoyi/ETDataset),
[GluonTS](https://github.com/awslabs/gluonts),
and the official implementations of all baselines listed above.

The code in `baselines/official/` remains under the terms of its original repositories.

## Contact

For questions, please open an issue.
