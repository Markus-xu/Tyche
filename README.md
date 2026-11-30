<div align="center">

# Tyche: One Step Flow for Efficient Probabilistic Weather Forecasting

[![arXiv](https://img.shields.io/badge/arXiv-2605.06916-b31b1b.svg)](https://arxiv.org/abs/2605.06916v2)
[![PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](https://arxiv.org/pdf/2605.06916v2)

**Fan Xu**<sup>1,2,&#42;</sup>, **Yuan Gao**<sup>3,&#42;</sup>, **Kun Wang**<sup>4</sup>, **Rui Su**<sup>2,†</sup>, **Fenghua Ling**<sup>5</sup>, **Hao Wu**<sup>3,†</sup>, **Wanli Ouyang**<sup>2,6,†</sup>

<sup>1</sup> University of Science and Technology of China · <sup>2</sup> Shenzhen Loop Area Institute · <sup>3</sup> Tsinghua University<br>
<sup>4</sup> Nanyang Technological University · <sup>5</sup> Shanghai AI Lab · <sup>6</sup> The Chinese University of Hong Kong

<sub>* Equal contribution &nbsp;·&nbsp; † Corresponding author</sub>

</div>

---

## Overview

<p align="center">
  <a href="docs/figures/framework.png">
    <img src="docs/figures/framework.png" width="96%" alt="Tyche framework showing one-step generative transport, the conditional Swin velocity network, and curriculum fine-tuning">
  </a>
</p>

**Tyche framework.** A conditional Swin network learns an average-velocity field for one-step transport from noise to a future weather state. Curriculum fine-tuning uses CRPS to calibrate autoregressive ensemble forecasts. [Figure 2 in the paper](https://arxiv.org/html/2605.06916v2#S4.F2)

This repository contains single-step MeanFlow pretraining and multi-step curriculum fine-tuning on 6-hourly weather fields.

## Results

### Table 1 · Forecast RMSE

Latitude-weighted RMSE on ERA5 from 6 hours to 10 days. Each probabilistic model is evaluated using one forecast member. Bold marks the lowest RMSE in each column, and italics mark the second lowest. [Table 1 in the paper](https://arxiv.org/html/2605.06916v2#S5.T1)

<table>
<thead>
  <tr>
    <th rowspan="2">Model</th>
    <th colspan="3">6-Hour</th>
    <th colspan="3">1-Day</th>
    <th colspan="3">3-Day</th>
    <th colspan="3">7-Day</th>
    <th colspan="3">10-Day</th>
  </tr>
  <tr>
    <th>u10</th><th>t2m</th><th>mslp</th>
    <th>u10</th><th>t2m</th><th>mslp</th>
    <th>u10</th><th>t2m</th><th>mslp</th>
    <th>u10</th><th>t2m</th><th>mslp</th>
    <th>u10</th><th>t2m</th><th>mslp</th>
  </tr>
</thead>
<tbody>
  <tr>
    <th scope="row">Pangu</th>
    <td>0.58</td><td>0.92</td><td>0.64</td>
    <td>1.14</td><td>1.50</td><td>1.47</td>
    <td>2.53</td><td>1.90</td><td>3.62</td>
    <td>4.05</td><td><em>3.23</em></td><td>7.02</td>
    <td><em>4.85</em></td><td><em>4.05</em></td><td>10.29</td>
  </tr>
  <tr>
    <th scope="row">GraphCast</th>
    <td><strong>0.48</strong></td><td><strong>0.75</strong></td><td><em>0.53</em></td>
    <td><strong>0.96</strong></td><td><em>1.24</em></td><td><em>1.09</em></td>
    <td>2.21</td><td>2.28</td><td>2.86</td>
    <td><em>3.97</em></td><td>3.62</td><td><em>6.64</em></td>
    <td>4.94</td><td>4.50</td><td>10.28</td>
  </tr>
  <tr>
    <th scope="row">ARCI</th>
    <td>0.89</td><td>1.41</td><td>0.95</td>
    <td>1.45</td><td>2.40</td><td>1.63</td>
    <td>2.75</td><td>3.55</td><td>3.50</td>
    <td>5.32</td><td>5.23</td><td>8.47</td>
    <td>5.92</td><td>6.37</td><td>11.26</td>
  </tr>
  <tr>
    <th scope="row">Swift</th>
    <td>0.85</td><td>1.32</td><td>0.88</td>
    <td>1.46</td><td>2.32</td><td>1.56</td>
    <td>2.81</td><td>3.32</td><td>3.26</td>
    <td>5.14</td><td>5.11</td><td>7.54</td>
    <td>5.24</td><td>5.58</td><td>10.49</td>
  </tr>
  <tr>
    <th scope="row">ArchesGen</th>
    <td>0.62</td><td>0.82</td><td>0.57</td>
    <td>1.11</td><td>1.25</td><td>1.27</td>
    <td><em>2.15</em></td><td><em>1.88</em></td><td><em>2.71</em></td>
    <td>4.25</td><td>3.35</td><td>6.84</td>
    <td>4.88</td><td>4.17</td><td><em>9.91</em></td>
  </tr>
  <tr>
    <th scope="row">Tyche (Our)</th>
    <td><em>0.51</em></td><td><em>0.76</em></td><td><strong>0.49</strong></td>
    <td><em>1.09</em></td><td><strong>1.19</strong></td><td><strong>0.93</strong></td>
    <td><strong>2.13</strong></td><td><strong>1.68</strong></td><td><strong>2.49</strong></td>
    <td><strong>3.89</strong></td><td><strong>2.77</strong></td><td><strong>6.03</strong></td>
    <td><strong>4.71</strong></td><td><strong>3.74</strong></td><td><strong>8.58</strong></td>
  </tr>
</tbody>
</table>

### Figure 3 · Seven-day forecasts

<p align="center">
  <a href="docs/figures/seven-day-forecasts.png">
    <img src="docs/figures/seven-day-forecasts.png" width="96%" alt="Seven-day forecasts for 10 m zonal wind, 2 m temperature, mean sea-level pressure, and 500 hPa geopotential">
  </a>
</p>

The comparison shows 10 m zonal wind (u10), 2 m temperature (t2m), mean sea-level pressure (mslp), and geopotential at 500 hPa (z7). [Figure 3 in the paper](https://arxiv.org/html/2605.06916v2#S5.F3)

## Installation

Training uses PyTorch distributed data parallel with NCCL on a single machine with one or more NVIDIA GPUs. Install a CUDA-enabled PyTorch build for your system, then install the repository dependencies.

```bash
python -m pip install -r requirements.txt
```

## Prepare the data

By default, the training script looks for `data/train/*.h5`, `data/valid/*.h5`, `data/mean.npy`, and `data/std.npy`. Supply separate training and validation files and compute the per-channel statistics from the training split.

Each HDF5 file should contain a chronological `fields` dataset with shape `[time, 69, height, width]` and a 6-hour interval between frames. The loader takes the first 120 rows and 240 columns. It replaces NaNs with zeros before z-score normalization. Store the mean and standard deviation as NumPy arrays of shape `[1, 69, 1, 1]`, in the same channel order as the data.

| Channels | Variables |
| --- | --- |
| 0–64 | Geopotential, specific humidity, temperature, zonal wind, and meridional wind, each on 13 pressure levels |
| 65–68 | 10 m zonal wind, 10 m meridional wind, 2 m temperature, and mean sea level pressure |

The original sampling rule selects every third frame and generally pairs it with the next frame. It assigns the sample count from the first file to every file in the split and pairs the last sampled frame in each file with itself. Use files compatible with that indexing convention when reproducing the base run.

## Train

Run from the repository root with a process per GPU. Set `--nproc-per-node=1` for a single GPU.

```bash
torchrun --standalone --nproc-per-node=4 train.py \
  --train-data-path /path/to/train \
  --valid-data-path /path/to/valid \
  --mean-path /path/to/mean.npy \
  --std-path /path/to/std.npy \
  --output-dir runs/tyche \
  --num-epoch 300 \
  --lr 1e-4
```

The default model uses 69 input and output channels, a 120 × 240 grid, 2 × 2 patches, 10 × 10 attention windows, and 12 layers. Training uses AdamW and a batch size of one per GPU. Under the original selection rule, rank 0 saves the best weights using its validation shard. The script also uses that shard for the final check.

The output directory contains `logs/` and `checkpoints/`. The best checkpoint is a PyTorch state dict with `module.model.*` keys. A run that finds a checkpoint with the same run name loads those model weights and starts with a fresh optimizer. Use a new output directory to train from scratch.

## Curriculum fine-tuning

Start from a base checkpoint and supply a held-out test directory in the same HDF5 format. Use the same channel statistics as in base training.

```bash
python -m finetuning.curriculum_finetune \
  --pretrained-path /path/to/base_best_model.pth \
  --train-data-path /path/to/train \
  --valid-data-path /path/to/valid \
  --test-data-path /path/to/test \
  --mean-path /path/to/mean.npy \
  --std-path /path/to/std.npy \
  --stage-steps 1,2 \
  --epochs-per-stage 20,20 \
  --num-ensemble 2 \
  --num-steps 1 \
  --checkpoint-dir runs/curriculum/checkpoints \
  --log-dir runs/curriculum/logs
```

For multi-GPU fine-tuning on one machine, replace `python -m` with `torchrun --standalone --nproc-per-node=4 -m` and set the process count to match the available GPUs.

The default curriculum forecasts 6 hours in the first stage and 12 hours in the second. Each training example contains a complete future window from one HDF5 file. The model feeds each ensemble member's prediction back into the next forecast step and scores the last step against its corresponding target with CRPS. `--stage-steps` sets the number of forecast steps at each stage, and `--num-steps` sets the number of MeanFlow solver steps within each forecast.

Each stage saves the weights with the lowest validation CRPS as `*_stage<N>_h<H>_best.pth`. The next stage starts from those weights. The final stage's best weights are evaluated on the test split and saved as `*_final.pth`. The fine-tuning checkpoints contain the bare Tyche backbone state dict.

## Repository layout

| Path | Contents |
| --- | --- |
| `train.py` | Distributed MeanFlow training and validation |
| `finetuning/curriculum_finetune.py` | Multi-step ensemble rollouts and CRPS fine-tuning |
| `models/Tyche.py` | Tyche backbone and model configurations |
| `dataloader_api/dataloader.py` | HDF5 dataset, sampling, and normalization |
| `generating/loss.py` | MeanFlow training objective |
| `generating/precond.py` | MeanFlow model wrapper |
